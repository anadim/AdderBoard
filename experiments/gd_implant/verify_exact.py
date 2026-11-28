"""Checks that one forward pass with the implant (core.step) is bit-for-bit
identical to autograd + torch.optim.SGD.step() on the same objective.
  SFT: correct examples (sequence ends in R1) -> mean answer-token NLL.
  RL : the model samples its own answer, the environment appends R1 if the whole
       answer is right and R0 if not -> REINFORCE with 0/1 reward."""
import torch
from core import *

torch.set_num_threads(4)
B, LR, STEPS = 64, 0.5, 40
print("host params:", n_params())


def sample_answers(R, seq, gen):
    """Outside the net: the decode loop samples, and the environment appends a reward token."""
    seq = seq.clone()
    with torch.no_grad():
        for i in range(NANS):                      # autoregressive sampling of answer digits
            Xt, Xp = onehot_inputs(seq)
            logp, _ = forward(R, Xt, Xp)
            probs = logp[:, 21 + i, :10].exp()
            seq[:, 22 + i] = torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=gen)[:, 0]
    return seq


def make_stream(mode, R0_, gen):
    out = []
    for _ in range(STEPS):
        seq, ans = make_batch(B, gen)
        if mode == "rl":
            seq = sample_answers(R0_, seq, gen)
            correct = (seq[:, 22:33] == ans).all(-1)
            seq[:, 33] = torch.where(correct, R1, R0)
        out.append(seq)
    return out


def run_reference(R0_, stream, phi0):
    P = {k: v.clone().requires_grad_(True) for k, v in R0_.items()}
    opt = torch.optim.SGD(list(P.values()), lr=LR)
    for seq in stream:
        Xt, Xp = onehot_inputs(seq)
        M = learn_signal(phi0, Xt)
        logp, _ = forward(P, Xt, Xp)
        opt.zero_grad()
        reference_loss(logp, M).backward()
        opt.step()
    return {k: v.detach() for k, v in P.items()}


def run_implant(R0_, stream, phi0):
    R, st = {k: v.clone() for k, v in R0_.items()}, init_state()
    with torch.no_grad():
        for seq in stream:
            _, R, st = step(R, st, phi0, seq)          # inference pass == learning step
    return R


gen = torch.Generator().manual_seed(7)
Rinit = init_regs(0)
phi0 = init_implant(LR, B)
all_ok = True
for mode in ["sft", "rl"]:
    stream = make_stream(mode, Rinit, gen)
    if mode == "rl":
        print(f"  rl stream: {sum((s[:,33]==R1).sum().item() for s in stream)} rewarded sequences of {B*STEPS}")
    a, b = run_reference(Rinit, stream, phi0), run_implant(Rinit, stream, phi0)
    same = all(torch.equal(a[k], b[k]) for k in a)
    maxd = max((a[k] - b[k]).abs().max().item() for k in a)
    moved = max((a[k] - Rinit[k]).abs().max().item() for k in a)
    all_ok &= same
    print(f"{mode}: {STEPS} steps, weights bit-identical to autograd+SGD: {same}  (max|diff|={maxd:.1e}, max weight change {moved:.2e})")

# one step: every gradient tensor
seq, _ = make_batch(B, gen)
Xt, Xp = onehot_inputs(seq)
P = {k: v.clone().requires_grad_(True) for k, v in Rinit.items()}
logp, _ = forward(P, Xt, Xp)
reference_loss(logp, learn_signal(phi0, Xt)).backward()
with torch.no_grad():
    logp2, cache = forward(Rinit, Xt, Xp)
    G = implant_grads(Rinit, cache, output_error(phi0, cache, learn_signal(phi0, Xt)))
g_ok = all(torch.equal(P[k].grad, G[k]) for k in P)
all_ok &= g_ok
print("per-register gradients bit-identical:", g_ok)
# the objective really is mean token cross-entropy
ce = torch.nn.functional.cross_entropy(logp2[:, 21:32].reshape(-1, NT), seq[:, 22:33].reshape(-1))
print(f"reference loss {reference_loss(logp2, learn_signal(phi0, Xt)).item():.7f}  vs  F.cross_entropy {ce.item():.7f}")
print("ALL BIT-EXACT" if all_ok else "MISMATCH")
