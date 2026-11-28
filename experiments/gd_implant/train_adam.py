"""Best-effort standard training (AdamW) of the 102k adder, using fused exact gradients."""
import argparse, json, math, time, torch
from fast import *

ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--bs", type=int, default=256); ap.add_argument("--wd", type=float, default=0.0)
ap.add_argument("--b2", type=float, default=0.99); ap.add_argument("--warmup", type=int, default=500)
ap.add_argument("--sched", default="cos"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--opt", default="adam")
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--stop_at", type=float, default=0.995)
ap.add_argument("--save", default=None); ap.add_argument("--save_at", type=float, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args(); torch.set_num_threads(1)
test_seq, test_ans = make_batch(5000, torch.Generator().manual_seed(2025))
gen = torch.Generator().manual_seed(1000 + a.seed)
R = {k: v.requires_grad_(False) for k, v in init_regs(a.seed).items()}
phi = init_implant(a.lr, a.bs)
P = list(R.values())
opt = (torch.optim.AdamW(P, lr=a.lr, betas=(0.9, a.b2), weight_decay=a.wd) if a.opt == "adam"
       else torch.optim.SGD(P, lr=a.lr, momentum=0.9))
log, t0, saved = [], time.time(), False
for s in range(1, a.steps + 1):
    f = min(1, s / a.warmup) * (0.5 * (1 + math.cos(math.pi * s / a.steps)) if a.sched == "cos" else 1.0)
    for g in opt.param_groups: g["lr"] = a.lr * f
    seq, _ = make_batch(a.bs, gen)
    G, L = compiled_grads(R, phi, seq)
    gn = math.sqrt(sum((g * g).sum().item() for g in G.values()))
    sc = min(1.0, a.clip / (gn + 1e-12)) if a.clip > 0 else 1.0
    for k in R: R[k].grad = G[k] * sc
    opt.step()
    if s % a.eval_every == 0 or s == a.steps:
        acc = exact_match(R, test_seq, test_ans)
        log.append(dict(step=s, loss=L.item(), acc=acc, gnorm=gn))
        print(f"step {s} loss {L.item():.4f} |g| {gn:.3f} test_exact {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(dict(args=vars(a), log=log), open(a.out, "w"))
        if a.save and a.save_at and acc >= a.save_at and not saved:
            torch.save({k: v.detach() for k, v in R.items()}, a.save); saved = True
        if acc >= a.stop_at or not math.isfinite(L.item()): break
if a.save and not saved: torch.save({k: v.detach() for k, v in R.items()}, a.save)
