"""Reference training curves for the 102k adder.
  --opt adam : AdamW (autograd), warmup + cosine
  --opt sgdm : SGD + momentum 0.9 (autograd), warmup + cosine
  --opt sgd  : the GD implant at its exact-SGD init (training happens only through inference passes)
"""
import argparse, json, math, time, torch
from core import *

ap = argparse.ArgumentParser()
ap.add_argument("--opt", default="adam")
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--steps", type=int, default=8000)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--warmup", type=int, default=300)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--stop_at", type=float, default=0.995)
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.set_num_threads(1)

test_seq, test_ans = make_batch(5000, torch.Generator().manual_seed(2025))
gen = torch.Generator().manual_seed(1000 + args.seed)
R = init_regs(args.seed)
phi = init_implant(args.lr, args.bs)
if args.opt != "sgd":
    P = {k: v.requires_grad_(True) for k, v in R.items()}
    if args.opt == "adam":
        opt = torch.optim.AdamW(list(P.values()), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)
    else:
        opt = torch.optim.SGD(list(P.values()), lr=args.lr, momentum=0.9)
else:
    st = init_state()
log, t0 = [], time.time()
for stp in range(1, args.steps + 1):
    seq, _ = make_batch(args.bs, gen)
    if args.opt == "sgd":
        with torch.no_grad():
            logp, R, st = step(R, st, phi, seq)
        M = learn_signal(phi, onehot_inputs(seq)[0])
        loss = reference_loss(logp, M).item()
    else:
        f = min(1, stp / args.warmup) * 0.5 * (1 + math.cos(math.pi * stp / args.steps))
        for g in opt.param_groups:
            g["lr"] = args.lr * f
        Xt, Xp = onehot_inputs(seq)
        logp, _ = forward(P, Xt, Xp)
        L = reference_loss(logp, learn_signal(phi, Xt))
        opt.zero_grad(); L.backward(); opt.step()
        loss, R = L.item(), {k: v.detach() for k, v in P.items()}
    if stp % args.eval_every == 0 or stp == args.steps:
        acc = exact_match(R, test_seq, test_ans)
        log.append(dict(step=stp, loss=loss, acc=acc))
        print(f"{args.opt} lr={args.lr} step {stp} loss {loss:.4f} test_exact {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if not math.isfinite(loss) or acc >= args.stop_at:
            break
if args.out:
    json.dump(dict(args=vars(args), log=log), open(args.out, "w"))
