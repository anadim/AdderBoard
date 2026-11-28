"""Co-train the host and its weight-space optimizer.

The host learns ONLY through inference passes: every training sequence goes
through core.step(), and the implant writes the update into the registers.
There is no optimizer object for the host.

The implant's own weights (phi) are trained online by meta-gradient. Every K
inner steps we differentiate the loss on a fresh held-out batch, taken after
the K writes, back through those K writes (truncated backprop through
training, second order: the meta-gradient also flows through the implant's
backward wires and through the registers). phi starts at exact SGD.
"""
import argparse, json, math, time, torch
from core import *

ap = argparse.ArgumentParser()
ap.add_argument("--lr0", type=float, default=0.5)
ap.add_argument("--steps", type=int, default=8000)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--meta_lr", type=float, default=0.01)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--stop_at", type=float, default=0.995)
ap.add_argument("--freeze_from", default=None, help="replay a saved phi trajectory (no meta-learning)")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--out", default="results/cotrain.json")
args = ap.parse_args()
torch.set_num_threads(args.threads)

test_seq, test_ans = make_batch(5000, torch.Generator().manual_seed(2025))
gen = torch.Generator().manual_seed(1000 + args.seed)
vgen = torch.Generator().manual_seed(5000 + args.seed)
R, st = init_regs(args.seed), init_state()
phi = {k: v.clone().requires_grad_(True) for k, v in init_implant(args.lr0, args.bs).items()}

# Meta-step sizes per kind of implant weight (Adam takes absolute steps, so each
# step is matched to the weight's natural scale).
def group(k):
    if k.startswith("lr:"): return 0.05 * args.lr0 * args.meta_lr / 0.01
    if k.startswith(("mom:", "ada:")): return args.meta_lr
    if k.startswith(("s1:", "s2:")): return 0.3 * args.meta_lr
    if k == "gpos": return 0.01 * args.meta_lr / (args.bs * NANS)
    if k == "b2": return 0.01 * args.meta_lr
    if k == "ain": return args.meta_lr * args.bs
    return 0.1 * args.meta_lr      # S, Sr, ur, A1, A2
meta_opt = torch.optim.Adam([{"params": [phi[k]], "lr": group(k)} for k in phi], betas=(0.9, 0.99))
clamps = {"mom:": (0.0, 0.99), "ada:": (0.0, 1.0)}

replay = None
if args.freeze_from:
    replay = torch.load(args.freeze_from)

log, phi_traj, t0 = [], [], time.time()
stp = 0
meta_loss = float("nan")
while stp < args.steps:
    if replay is not None:
        snap = replay[min(len(replay) - 1, stp // args.K)]
        with torch.no_grad():
            for k in phi:
                phi[k].copy_(snap[k])
    Rk = {k: v.requires_grad_(False) for k, v in R.items()}
    sk = dict(st)
    with torch.set_grad_enabled(replay is None):
        for _ in range(args.K):
            seq, _ = make_batch(args.bs, gen)
            _, Rk, sk = step(Rk, sk, phi, seq)            # host learns by inference
            stp += 1
        if replay is None:
            vseq, _ = make_batch(args.bs, vgen)            # fresh held-out batch
            Xt, Xp = onehot_inputs(vseq)
            logp, _ = forward(Rk, Xt, Xp)
            M0 = learn_signal(init_implant(args.lr0, args.bs), Xt)   # fixed true objective
            L = reference_loss(logp, M0)
            meta_opt.zero_grad()
            L.backward()
            gn = torch.nn.utils.clip_grad_norm_(list(phi.values()), 1e9)
            ok = math.isfinite(L.item()) and math.isfinite(gn.item())
            if ok:
                # normalise the meta-gradient per tensor so a single huge step cannot blow up
                for p in phi.values():
                    if p.grad is not None:
                        p.grad.clamp_(-1e6, 1e6)
                meta_opt.step()
            with torch.no_grad():
                for k, p in phi.items():
                    for pre, (lo, hi) in clamps.items():
                        if k.startswith(pre):
                            p.clamp_(lo, hi)
                    if k.startswith("lr:"):
                        p.clamp_(min=0.0)
            meta_loss = L.item()
    R = {k: v.detach() for k, v in Rk.items()}
    st = {k: v.detach() for k, v in sk.items()}
    if replay is None:
        phi_traj.append({k: v.detach().clone() for k, v in phi.items()})
    if stp % args.eval_every == 0 or stp >= args.steps:
        acc = exact_match(R, test_seq, test_ans)
        lrs = [phi[k].item() for k in phi if k.startswith("lr:")]
        moms = [phi[k].item() for k in phi if k.startswith("mom:")]
        adas = [phi[k].item() for k in phi if k.startswith("ada:")]
        sch = phi["s1:Wu"].item()
        tt = st["t"].item()
        eff = [phi[f"lr:{k}"].item() * math.exp(phi[f"s1:{k}"].item() * math.log1p(tt) + phi[f"s2:{k}"].item() * math.log1p(tt) ** 2)
               for k in reg_shapes()]
        rec = dict(step=stp, meta_loss=meta_loss, acc=acc, lr_mean=sum(eff) / len(eff),
                   mom_mean=sum(moms) / len(moms), ada_mean=sum(adas) / len(adas),
                   eff_lr={k: e for k, e in zip(reg_shapes(), eff)},
                   mom={k[4:]: phi[k].item() for k in phi if k.startswith("mom:")},
                   ada={k[4:]: phi[k].item() for k in phi if k.startswith("ada:")},
                   A2norm=phi["A2"].norm().item(), b2=phi["b2"].item())
        log.append(rec)
        print(f"step {stp} val_loss {meta_loss:.4f} test_exact {acc:.4f} | eff_lr {rec['lr_mean']:.3f} "
              f"mom {rec['mom_mean']:.3f} ada {rec['ada_mean']:.3f} |A2| {rec['A2norm']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(dict(args=vars(args), log=log), open(args.out, "w"))
        if replay is None:
            torch.save(phi_traj, args.out.replace(".json", "_phi.pt"))
        if acc >= args.stop_at or not all(math.isfinite(v.abs().max().item()) for v in R.values()):
            break
