"""Fused CPU kernels for (a) the normal model trained by autograd+SGD and
(b) the host+implant inference-learning step.

No GPU here (Xeon Sapphire Rapids, AVX-512 + AMX), so the PTX/SASS route does
not apply. The hardware-native equivalent is inductor: it fuses each whole step
into a few generated C++/OpenMP kernels vectorized for AVX-512, with GEMMs
through oneDNN/MKL. The whole step becomes one graph: forward, implant
backward-wires, write heads and register update.
"""
import time, torch, argparse
import torch._inductor.config as icfg
from core import *

icfg.cpp.simdlen = 512            # AVX-512 lanes
icfg.freezing = False


def sgd_step_autograd(P, phi, seq, lr):
    """normal model: forward, autograd backward, SGD."""
    Xt, Xp = onehot_inputs(seq)
    logp, _ = forward(P, Xt, Xp)
    L = reference_loss(logp, learn_signal(phi, Xt))
    gs = torch.autograd.grad(L, list(P.values()))
    return {k: torch.add(v, g, alpha=-lr) for (k, v), g in zip(P.items(), gs)}


def implant_step_nograd(R, st, phi, seq):
    with torch.no_grad():
        _, R2, st2 = step(R, st, phi, seq)
    return R2, st2


compiled_implant = torch.compile(implant_step_nograd, fullgraph=True, dynamic=False)
compiled_sgd = torch.compile(sgd_step_autograd, fullgraph=False, dynamic=False)
compiled_step = torch.compile(step, fullgraph=True, dynamic=False)   # differentiable (meta-training)


def bench(fn, args, n=20):
    for _ in range(3):
        fn(*args)
    t = time.time()
    for _ in range(n):
        fn(*args)
    return (time.time() - t) / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=1); a = ap.parse_args()
    torch.set_num_threads(a.threads)
    B, LR = 128, 0.5
    gen = torch.Generator().manual_seed(0)
    R, st, phi = init_regs(0), init_state(), init_implant(LR, B)
    seq, _ = make_batch(B, gen)
    P = {k: v.clone().requires_grad_(True) for k, v in R.items()}
    print(f"threads={a.threads}")
    te = bench(lambda: sgd_step_autograd(P, phi, seq, LR), ())
    tc = bench(lambda: compiled_sgd(P, phi, seq, LR), ())
    print(f"normal model  autograd+SGD : eager {te*1e3:.1f} ms  fused {tc*1e3:.1f} ms  ({te/tc:.2f}x)")
    ti = bench(lambda: implant_step_nograd(R, st, phi, seq), ())
    tic = bench(lambda: compiled_implant(R, st, phi, seq), ())
    print(f"host+implant inference step: eager {ti*1e3:.1f} ms  fused {tic*1e3:.1f} ms  ({ti/tic:.2f}x)")
    # agreement of the fused kernels
    Ra = compiled_sgd(P, phi, seq, LR)
    Rb, _ = compiled_implant(R, st, phi, seq)
    Re, _ = implant_step_nograd(R, st, phi, seq)
    d1 = max((Ra[k] - Rb[k]).abs().max().item() for k in R)
    d2 = max((Re[k] - Rb[k]).abs().max().item() for k in R)
    print(f"fused implant vs fused autograd-SGD: bit-identical={d1==0} max|diff|={d1:.2e};  fused vs eager implant max|diff|={d2:.2e}")


def ref_loss_fn(P, phi, seq):
    Xt, Xp = onehot_inputs(seq)
    logp, _ = forward(P, Xt, Xp)
    return reference_loss(logp, learn_signal(phi, Xt))


compiled_loss = torch.compile(ref_loss_fn, fullgraph=True, dynamic=False)   # AOTAutograd -> fused fwd + bwd kernels


def grads_fn(R, phi, seq):
    """Fused exact gradient of the reference loss (== autograd, bit-identical in fused form)."""
    with torch.no_grad():
        Xt, Xp = onehot_inputs(seq)
        logp, cache = forward(R, Xt, Xp)
        M = learn_signal(phi, Xt)
        G = implant_grads(R, cache, output_error(phi, cache, M))
        return G, reference_loss(logp, M)


compiled_grads = torch.compile(grads_fn, fullgraph=True, dynamic=False)
