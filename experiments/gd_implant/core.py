"""
A ~100k-parameter transformer for 10-digit addition, plus a gradient-descent
implant: a weight-space module that runs inside the forward pass and writes
one exact SGD / REINFORCE step into the model's weight registers.

Rules followed (no programmatic logic in the forward pass):
  * The forward pass is one fixed dataflow graph: matmuls by weight tensors,
    elementwise products (gating), and pointwise nonlinearities
    (exp, log, rsqrt, sqrt, relu, reciprocal). Every reduction or broadcast
    is a matmul by a ones-vector. There are no Python slices on positions,
    no gathers or scatters on targets, no branches, and no task logic.
  * The model's own weights are registers. The implant reads them through tied
    "backward wires" (multiplying by R^T) and writes them with outer-product
    write heads:  R <- R - lr * u,  u = f(sum_t a_t delta_t^T).
  * Everything the implant uses is a trainable nn-style parameter:
    next-token reader, reward reader, position gate, error-transform MLP,
    write strengths, momentum and Adam-mix coefficients, and the schedule.
    Its optimizer state is held in registers (m, v, step counter).
  * At init, the implant's parameters take exact-SGD values. One forward pass
    with the implant is then bit-for-bit identical to
    loss.backward(); torch.optim.SGD.step().

Sequence (LSB-first):  a0..a9 + b0..b9 = s0..s10 <R>   (34 tokens)
<R> is a reward token appended by the environment / data source:
    R1 = "this sequence is correct / rewarded",  R0 = not.
SFT on correct examples = sequences ending in R1. REINFORCE with 0/1 reward
= the model's own samples, closed by R1 or R0.
"""
import math
import torch
import torch.nn.functional as F

NT = 14                       # tokens: 0-9, '+', '=', R0, R1
PLUS, EQ, R0, R1 = 10, 11, 12, 13
ND = 10
T = 34
ANS_POS = list(range(21, 32))     # used only to *initialise* the position gate
NANS = 11
CFG = dict(d=64, H=4, F=256, L=2)


# ----------------------------------------------------------------------------- data (outside the net)
def digits(x, n):
    return torch.stack([(x // 10 ** i) % 10 for i in range(n)], 1)


def make_batch(B, gen):
    """Returns (token ids (B,34) ending in R1, answer digits (B,11))."""
    a = torch.randint(0, 10 ** ND, (B,), generator=gen)
    b = torch.randint(0, 10 ** ND, (B,), generator=gen)
    s = digits(a + b, ND + 1)
    seq = torch.cat([digits(a, ND), torch.full((B, 1), PLUS), digits(b, ND),
                     torch.full((B, 1), EQ), s, torch.full((B, 1), R1)], 1)
    return seq, s


def onehot_inputs(seq):
    """Token one-hot (B,T,14) and position one-hot (B,T,T): the raw input channels."""
    B = seq.shape[0]
    return F.one_hot(seq, NT).float(), torch.eye(T).expand(B, T, T)


# ----------------------------------------------------------------------------- fixed architecture constants
class K:
    """Fixed, architecture-defining linear maps (like a causal mask). They are
    weights too; we just do not train them."""
    def __init__(self, cfg=CFG):
        d = cfg["d"]
        self.C = torch.eye(d) - torch.full((d, d), 1.0 / d)    # centring
        self.md = torch.full((d, 1), 1.0 / d)                  # mean
        self.od = torch.ones(1, d)                             # broadcast over d
        self.Mc = torch.tril(torch.ones(T, T))                 # causal mask (multiplicative)
        self.oT = torch.ones(T, 1)
        self.oTr = torch.ones(1, T)
        self.oV = torch.ones(NT, 1)
        self.oVr = torch.ones(1, NT)
KC = K()


# ----------------------------------------------------------------------------- registers (= model weights)
def reg_shapes(cfg=CFG):
    d, Fh, L = cfg["d"], cfg["F"], cfg["L"]
    s = {"Emb": (NT + T, d)}
    for l in range(L):
        s.update({f"{l}.Wqkv": (d, 3 * d), f"{l}.Wo": (d, d), f"{l}.W1": (d, Fh), f"{l}.W2": (Fh, d)})
    s["Wu"] = (d, NT)
    return s


def init_regs(seed, cfg=CFG):
    g = torch.Generator().manual_seed(seed)
    L = cfg["L"]
    p = {}
    for k, shp in reg_shapes(cfg).items():
        if k == "Emb":
            p[k] = torch.randn(shp, generator=g)
        else:
            std = 1 / math.sqrt(shp[0])
            if k.endswith("Wo") or k.endswith("W2"):
                std /= math.sqrt(2 * L)
            p[k] = torch.randn(shp, generator=g) * std
    return p


def n_params(cfg=CFG):
    return sum(math.prod(s) for s in reg_shapes(cfg).values())


# ----------------------------------------------------------------------------- forward (host model)
def mm(x, W):
    """(..., a) @ (a, b) as one GEMM (what torch.matmul folds to)."""
    sh = x.shape
    return x.reshape(-1, sh[-1]).mm(W).view(*sh[:-1], W.shape[1])


def ln_fwd(x):
    xc = mm(x, KC.C)
    var = mm(xc.pow(2), KC.md)
    rstd = (var + 1e-5).rsqrt()
    rb = mm(rstd, KC.od)
    return xc * rb, (xc, rstd, rb)


def forward(R, Xtok, Xpos, cfg=CFG):
    d, H, L = cfg["d"], cfg["H"], cfg["L"]
    hd = d // H
    B = Xtok.shape[0]
    U = torch.cat([Xtok, Xpos], -1)
    x = mm(U, R["Emb"])
    cache = {"U": U, "layers": []}
    for l in range(L):
        c = {}
        y, c["ln1"] = ln_fwd(x)
        c["y"] = y
        q, k, v = mm(y, R[f"{l}.Wqkv"]).split(d, -1)
        q = q.view(B, T, H, hd).transpose(1, 2)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
        es = torch.exp(s)
        e = es * KC.Mc
        den = torch.matmul(e, KC.oT)
        denb = torch.matmul(den, KC.oTr)
        a = e / denb
        o = torch.matmul(a, v)
        o2 = o.transpose(1, 2).reshape(B, T, d)
        c.update(q=q, k=k, v=v, es=es, e=e, denb=denb, a=a, o2=o2)
        x = x + mm(o2, R[f"{l}.Wo"])
        y2, c["ln2"] = ln_fwd(x)
        c["y2"] = y2
        r = torch.relu(mm(y2, R[f"{l}.W1"]))
        c["r"] = r
        x = x + mm(r, R[f"{l}.W2"])
        cache["layers"].append(c)
    yf, cache["lnf"] = ln_fwd(x)
    cache["yf"] = yf
    z = mm(yf, R["Wu"])
    ez = torch.exp(z)
    Zs = mm(ez, KC.oV)
    logp = z - mm(torch.log(Zs), KC.oVr)
    cache.update(z=z, ez=ez, Zs=Zs, logp=logp)
    return logp, cache


# ----------------------------------------------------------------------------- implant parameters (trainable)
def init_implant(lr, B, cfg=CFG, hidden=32):
    """Exact-SGD initialisation of every trainable implant weight."""
    S = torch.zeros(T, T)
    S[torch.arange(T - 1), torch.arange(1, T)] = 1.0          # read next token (shift head)
    Sr = torch.zeros(T, T); Sr[:, T - 1] = 1.0                 # every position reads the reward slot
    ur = torch.zeros(NT, 1); ur[R1, 0] = 1.0; ur[R0, 0] = -1.0   # oracle: correct -> +SFT, incorrect -> -SFT
    gpos = torch.zeros(T, 1); gpos[ANS_POS, 0] = 1.0 / (B * NANS)   # which positions learn, and how much
    g = torch.Generator().manual_seed(123)
    phi = {"S": S, "Sr": Sr, "ur": ur, "gpos": gpos,
           # error-transform MLP on [delta, p] -> delta correction (out weight zero => identity)
           "A1": torch.randn(2 * NT, hidden, generator=g) / math.sqrt(2 * NT),
           "A2": torch.zeros(hidden, NT), "ain": torch.tensor(float(B * NANS))}
    for k in reg_shapes(cfg):
        phi[f"lr:{k}"] = torch.tensor(float(lr))   # write strength
        phi[f"mom:{k}"] = torch.tensor(0.0)        # momentum coefficient
        phi[f"ada:{k}"] = torch.tensor(0.0)        # mix of Adam-normalised direction
        phi[f"s1:{k}"] = torch.tensor(0.0)         # schedule: lr * exp(s1*log1p(t) + s2*log1p(t)^2)
        phi[f"s2:{k}"] = torch.tensor(0.0)
    phi["b2"] = torch.tensor(0.999)
    return phi


def init_state(cfg=CFG):
    st = {"t": torch.tensor(0.0)}
    for k, shp in reg_shapes(cfg).items():
        st[f"m:{k}"] = torch.zeros(shp)
        st[f"v:{k}"] = torch.zeros(shp)
    return st


# ----------------------------------------------------------------------------- implant: reading the learning signal
def learn_signal(phi, Xtok):
    """M[b,t,:] = how much to push up log p(token) at position t.
    It multiplies the next token (read by the shift head), the reward (read from the
    reward slot) and the per-position gate. All of these are weights."""
    Ynext = torch.matmul(phi["S"], Xtok)                    # (B,T,NT)
    rew = mm(torch.matmul(phi["Sr"], Xtok), phi["ur"])      # (B,T,1)
    return Ynext * (rew * phi["gpos"])


def reference_loss(logp, M):
    """The objective the implant descends: -sum M * logp. With M from the init
    implant, this is mean answer-token NLL (SFT), or REINFORCE with 0/1 reward."""
    return -(M * logp).sum()


def output_error(phi, cache, M):
    """delta = dLoss/dz, computed by the implant's own units."""
    glogp = -M
    glZb = -glogp
    glZ = glZb.reshape(-1, NT).mm(KC.oVr.t()).view(*glogp.shape[:-1], 1)
    gZs = glZ / cache["Zs"]
    gez = gZs.reshape(-1, 1).mm(KC.oV.t()).view(glogp.shape)
    delta = glogp + gez * cache["ez"]
    # trainable error-transform (zero at init): delta += MLP([delta, softmax])
    p = cache["ez"] / mm(cache["Zs"], KC.oVr)
    corr = mm(torch.relu(mm(torch.cat([delta * phi["ain"], p], -1), phi["A1"])), phi["A2"])
    return delta + corr * mm(M, KC.oV)       # only where (and as much as) learning happens


# ----------------------------------------------------------------------------- implant: backward wires + write heads
def _W(x, g):      # write head: sum_t x_t g_t^T
    return x.reshape(-1, x.shape[-1]).t().mm(g.reshape(-1, g.shape[-1]))


def _B(g, W):      # backward wire tied to register W
    sh = g.shape
    return g.reshape(-1, sh[-1]).mm(W.t()).view(*sh[:-1], W.shape[0])


def ln_bwd(gy, cache):
    xc, rstd, rb = cache
    gxc = gy * rb
    grb = gy * xc
    grstd = _B(grb, KC.od)
    gvar = -0.5 * grstd * rstd.pow(3)
    gsq = _B(gvar, KC.md)
    gxc = gxc + gsq * (2 * xc.pow(1))
    return _B(gxc, KC.C)


def implant_grads(R, cache, delta, cfg=CFG):
    d, H, L = cfg["d"], cfg["H"], cfg["L"]
    hd = d // H
    B = delta.shape[0]
    G = {"Wu": _W(cache["yf"], delta)}
    gx = ln_bwd(_B(delta, R["Wu"]), cache["lnf"])
    for l in reversed(range(L)):
        c = cache["layers"][l]
        G[f"{l}.W2"] = _W(c["r"], gx)
        gh = _B(gx, R[f"{l}.W2"]) * (c["r"] > 0).float()      # ReLU-derivative gate
        G[f"{l}.W1"] = _W(c["y2"], gh)
        gx = gx + ln_bwd(_B(gh, R[f"{l}.W1"]), c["ln2"])
        G[f"{l}.Wo"] = _W(c["o2"], gx)
        go = _B(gx, R[f"{l}.Wo"]).view(B, T, H, hd).transpose(1, 2)
        ga = torch.matmul(go, c["v"].transpose(-2, -1))
        gv = torch.matmul(c["a"].transpose(-2, -1), go)
        ge = ga / c["denb"]
        gdenb = -ga * ((c["e"] / c["denb"]) / c["denb"])
        gden = torch.matmul(gdenb, KC.oTr.t())
        ge = ge + torch.matmul(gden, KC.oT.t())
        gs = (ge * KC.Mc) * c["es"]
        gs = gs * (1.0 / math.sqrt(hd))
        gq = torch.matmul(gs, c["k"])
        gk = torch.matmul(c["q"].transpose(-2, -1), gs).transpose(-2, -1)
        gqkv = torch.cat([t.transpose(1, 2).reshape(B, T, d) for t in (gq, gk, gv)], -1)
        G[f"{l}.Wqkv"] = _W(c["y"], gqkv)
        gx = gx + ln_bwd(_B(gqkv, R[f"{l}.Wqkv"]), c["ln1"])
    G["Emb"] = _W(cache["U"], gx)
    return G


def write(R, st, phi, G):
    """Write rule: momentum + Adam-mix + schedule, all trainable. At init this is
    exactly R <- R - lr * G (identical to torch.optim.SGD)."""
    t = st["t"] + 1.0
    lt = torch.log1p(st["t"])
    newR, newst = {}, {"t": t}
    for k in R:
        m = phi[f"mom:{k}"] * st[f"m:{k}"] + G[k]
        v = phi["b2"] * st[f"v:{k}"] + (1 - phi["b2"]) * (G[k] * G[k])
        vhat = v / (1 - phi["b2"] ** t)
        u = m + phi[f"ada:{k}"] * (m / ((vhat + 1e-20).sqrt() + 1e-8) - m)
        lr = phi[f"lr:{k}"] * torch.exp(phi[f"s1:{k}"] * lt + phi[f"s2:{k}"] * lt * lt)
        newR[k] = torch.addcmul(R[k], -lr.reshape(1), u)
        newst[f"m:{k}"], newst[f"v:{k}"] = m, v
    return newR, newst


def step(R, st, phi, seq):
    """ONE forward pass of host + implant on a sequence. It returns the host's
    predictions and the new registers (the model after learning from this sequence)."""
    Xtok, Xpos = onehot_inputs(seq)
    logp, cache = forward(R, Xtok, Xpos)
    M = learn_signal(phi, Xtok)
    delta = output_error(phi, cache, M)
    G = implant_grads(R, cache, delta)
    newR, newst = write(R, st, phi, G)
    return logp, newR, newst


# ----------------------------------------------------------------------------- evaluation (outside the net)
@torch.no_grad()
def exact_match(R, seq, ans, bs=2500):
    """All 11 teacher-forced argmaxes correct  <=>  greedy autoregressive decode is exact."""
    ok = 0
    for i in range(0, seq.shape[0], bs):
        Xt, Xp = onehot_inputs(seq[i:i + bs])
        logp, _ = forward(R, Xt, Xp)
        pred = logp[:, 21:32].argmax(-1)
        ok += (pred == ans[i:i + bs]).all(-1).sum().item()
    return ok / seq.shape[0]
