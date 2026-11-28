# Handoff prompt for local Claude Code (with A100)

Paste everything below the line into Claude Code on the GPU machine, from a
checkout of `anadim/AdderBoard` on branch `claude/intelligent-hawking-fag6hc`.

---

You're continuing an experiment that a cloud session started (CPU only,
4 cores, no GPU). The code is in `experiments/gd_implant/` on branch
`claude/intelligent-hawking-fag6hc` of `anadim/AdderBoard`. This machine has an
A100, so port the fast paths to CUDA and run the full experiment. Read
`experiments/gd_implant/HANDOFF.md` (this file), then `core.py`, then the other
scripts.

## What the user asked for, verbatim, in order

1.
> I want you to run a simple experiment for me. I want to test a very simple idea. Start with a normal transformer for learning 10-digit addition and train it with the best method possible for that model, maybe mu and I don't know what. So you get 10-digit numbers and make the model 100k parameters so it trains fast. So you get a bunch of 10-digit numbers, you train on it with or without reversing the output, does not matter. Now, I want you to do some work similar to the weight space micro machine work. I want you to basically find the equivalent of an implant that is one step of gradient descent. So what I mean by that is literally in weight space implement one step of gradient descent on the output of that transformer. So for example, if the output of the transformer is correct, if its prediction is correct or not, it doesn't matter. So implement something that looks like RL or SFT on the output tokens in weight space. And then once you do that, make sure it's bit for bit identical to doing gradient descent or reinforce or RL, doesn't matter. And then I want you to do training on that module to converge as quickly as possible. So I want to see what happens when you co-train the model and its optimizer, which is now in weight space, to get faster convergence with regards to test error. How quickly can that converge?

2.
> So what is the point of this? The point of this is now, when I make inference on my model, every single correct example I give it, it actually trains the model itself as well. And it should be the case that even during normal RL, one step of RL reinforces the behavior, but also the inference trains the model at the same time.

> Look at my most recent blog on micro machines, Dimitris Papiliopoulos.

(The blog is "Weight-Space Micromachines: Brain Implants for LLMs",
https://dimitrisp.substack.com/p/weight-space-micromachines-brain, with code at
github.com/anadim/weight-space-micromachines. Key rules from it: an implant is
extra weights, plus registers where needed, that run inside the forward pass.
There is nothing programmatic around the model; the decode loop only samples.
An implant is bit-for-bit silent or exact by construction, and it can be RL'd
or trained along with the model.)

3.
> making sure to install faster kernels written in PTX. PyTorch may be very slow to create mega kernels in PTX or even SAS. SASS.

4.
> make sure there's absolutely no programmatic logic in the forward pass. Everything has to be weights that are trainable. And you can use registers and whatnot, it's all good.

5.
> So for RL, what you have to do is basically give input a problem that the model will answer. And yeah, you do kind of like a gRPO kind of a thing, but the trainer is attached. So when it's correct, it does a gradient update, like plus whatever SFT. When it's incorrect, minus SFT, kind of a thing.

> The idea basically is, depending on the correctness of the answer, let's say you have an oracle that someone says correct or not, and you learn from that. And the learner is embedded in the model. But you can do RL, like an external RL on top of the internal RL that you're effectively running.

6.
> The learning rate of the implant should also be part of the training algorithm, and you have to fuse a mega kernel so that both things are super fast, read and PDX optimized for the hardware that you have at hand, both the normal model and the one with the implant.

7.
> btw you can use my a100 gcr gpu

8.
> Can you pause and give me all the results you have, or like basically write the prompt? I want to continue on my local computer. [...] have the prompt and my text verbatim, say where the code is, and then I'll give the local Claude Code my GPU so it can run faster.

## What exists (all in `experiments/gd_implant/`)

| file | what it is |
|---|---|
| `core.py` | Host transformer, gradient-descent implant, data, eval. Read its docstring first. |
| `verify_exact.py` | Checks that implant writes are bit-identical to `autograd` + `torch.optim.SGD.step()` for SFT and RL. |
| `fast.py` | Fused kernels via `torch.compile`/inductor (CPU, AVX-512): `compiled_implant` (no-grad inference+learn step), `compiled_step` (differentiable, for meta-training), `compiled_grads` (fused exact gradient, used for the Adam baseline), plus a benchmark in `__main__`. |
| `train_adam.py` | Best-effort standard baseline (AdamW + warmup/cosine + clip + wd), using fused exact grads. |
| `baselines.py` | Older baseline script (eager autograd Adam / SGD-momentum, or the implant at its SGD init). |
| `cotrain.py` | Co-training: the host learns only through `step()`. The implant's weights are meta-learned online by truncated backprop through K inner writes (second order), with the loss on a fresh held-out batch as the meta-objective. Supports `--freeze_from` to replay a learned implant trajectory on a new seed. **Not yet run beyond a 48-step smoke test.** |
| `logs/`, `results/` | Raw logs and JSON curves of the runs listed below. |

### Host model (102,272 params)
- 2 layers, d=64, 4 heads, MLP 256 (ReLU), pre-LN with parameter-free LayerNorm, no biases, and learned token and position embeddings. The input is token one-hot concatenated with position one-hot, times one matrix `Emb`. The output head `Wu` is untied.
- Sequence (LSB-first, 34 tokens): `a0..a9 + b0..b9 = s0..s10 <R>`. `<R>` is a reward token appended by the data source or oracle: `R1` means correct, `R0` means incorrect. SFT on correct examples means sequences ending in `R1`.
- Test metric: exact match on 5,000 held-out pairs (seed 2025). All 11 teacher-forced argmaxes correct is equivalent to an exact greedy autoregressive decode.
- To satisfy request 4, the forward pass is written with no programmatic logic. Every reduction or broadcast is a matmul by a ones-vector. LayerNorm centering is the matrix `C = I - 11ᵀ/d`. Softmax is `exp`, a multiplicative causal mask, and a ones-matmul for the denominator, with no max-subtraction; watch for overflow at high learning rates. There are no slices, gathers or scatters on positions or targets.

### The implant: one SGD/REINFORCE step in weight space
`step(R, st, phi, seq)` is one forward pass of host plus implant. It returns the predictions and the **new registers**, i.e. the model after learning from that sequence. The host weights are registers. The implant is built from these weights and units:
- **Learning-signal readers** (trainable): `S`, a shift head that reads the next token (the target); `Sr` and `ur`, which read the reward token (init `R1 → +1`, `R0 → −1`, giving +SFT when correct and −SFT when incorrect); and `gpos`, a per-position gate (init `1/(B·11)` on the 11 answer positions, 0 elsewhere).
- **Output error units**: δ = ∂L/∂logits, computed from the log-softmax activations with the same primitive sequence autograd uses.
- **Backward wires**: multiplication by `Rᵀ`, tied to the live registers. **Gates**: elementwise products by local derivatives (the ReLU mask, the softmax/LayerNorm JVPs).
- **Write heads**: outer products `Σ_t a_t δ_tᵀ`, i.e. fast-weight / linear-attention-style writes.
- **Trainable write rule** (request 6: the implant's learning rate is a trained weight). Per register there is a learning rate `lr:*`, a momentum `mom:*` (register `m`), an Adam-mix `ada:*` (register `v`, shared `b2`), and a schedule `lr·exp(s1·log1p(t)+s2·log1p(t)²)` driven by a step-counter register `t`. There is also a zero-init error-transform MLP (`A1`, `A2`, `ain`). At init every one of these takes its exact-SGD value: momentum = Adam-mix = schedule = 0 and `A2` = 0. The write uses `torch.addcmul(R, -lr, u)`, which matches `SGD.step()`'s fused `add_(alpha=-lr)` bit for bit, unlike `R - lr*u`.

## Results so far (CPU)

**Bit-exactness**
- SFT: after 40 steps at lr 0.5, every register is bit-identical (`torch.equal`, max|diff| = 0) to `loss.backward(); torch.optim.SGD.step()`. Per-register gradients are bit-identical too. The loss equals `F.cross_entropy` to about 1e-7.
- An earlier version that used aten backward kernels and LN affine weights was also bit-exact for both SFT and REINFORCE.
- RL (±1 oracle) in the current version is **not yet properly verified**. Starting from an untrained model, every sample is wrong, so the stream is all −SFT at lr 0.5, and both the reference and the implant diverge to NaN. Redo the check from a partially trained checkpoint at a small learning rate (e.g. lr 0.05, 20 steps). `verify_exact.py` needs a checkpoint option.
- Fused kernels: the `torch.compile`d implant step is bit-identical to `torch.compile`d autograd+SGD. Both differ from eager by about 6e-8, because the fused kernels reorder floating-point ops.

**Speed** (1 CPU thread, B=128): eager autograd fwd+bwd 75 ms, inductor autograd 97 ms (slower), eager implant step 108 ms, **fused implant step 58 ms**. An unfused co-training step with K=8 takes about 0.44 s per inner step.

**Baselines** (test exact match; batch B; total steps in parentheses)

| run | recipe | result |
|---|---|---|
| `adam_b` | **AdamW lr 3e-3, B=256, wd 0.1, β=(0.9, 0.99), clip 1.0, warmup 500, cosine (20k)** | **99.24% at step 2000** (loss 0.003); stopped by pause |
| `adam_a` | same, lr 1e-3, wd 0 | 0% at step 2000 (loss 1.26, still dropping) |
| `adam_c` | lr 1e-3, B=512, β2 0.98 | 0% at step 1000 |
| `adam_d` | lr 5e-4, B=128, β2 0.999, no clip | 0% at step 4000 (loss 1.25) |
| `base_adam_1e-3` | AdamW lr 1e-3, B=128, β2 0.98, no wd/clip, cosine 8k | 0.14% at 8k (loss 0.62) |
| `base_adam_3e-3` | same, lr 3e-3 | 0% at 8k (loss 1.05) |
| `base_sgd_0.5` | implant at exact-SGD init, lr 0.5, B=128, constant | 0% at 7.25k (loss 1.89); plain SGD is very slow |
| `base_sgd_2.0` | same, lr 2.0 | NaN by step 250 (no max-subtraction in softmax) |

Weight decay plus clipping plus a higher learning rate is what made Adam converge. Plain SGD, the implant at its init, is far slower. That gap is exactly the room the co-trained implant should close.

## What remains (suggested order)
1. **Port to the A100** (requests 3 and 6). Move all tensors to CUDA and use `torch.compile` with `mode="max-autotune"` for `step`, the fused grads and the meta-unroll; CUDA graphs help a lot at this tiny size. Then consider a hand-fused kernel (Triton, or CUDA/PTX for the user's "PTX/SASS megakernel" request): the whole model is about 100k params and fits in shared memory and registers, so one persistent kernel can run forward, implant backward and write per step. Keep the eager fp32 path as the bit-exactness reference. Check whether the fused GPU implant is still bit-identical to fused autograd+SGD, and report honestly if it isn't (avoid TF32: `torch.backends.cuda.matmul.allow_tf32=False`).
2. Fix the RL verification (above). Then implement **internal RL**: the model samples an answer (the decode loop only samples), the oracle appends `R1` or `R0`, and the same `step()` does +SFT or −SFT. From scratch, full-answer reward is ~never positive, so start RL from an SFT-warmed checkpoint (`train_adam.py --save ... --save_at 0.3`) or mix SFT and RL. GRPO-style group baselines could be a reward-baseline register in the implant, init 0 so it stays exact REINFORCE.
3. **Co-train the host and its implant** (`cotrain.py`), comparing steps to 99% test exact match against: SGD (implant at init, tuned learning rate), the best AdamW (`adam_b` recipe), and SGD-momentum. Learning rates, momentum, Adam-mix, the schedule, readers, gates and the error MLP are all meta-trained. Report the extra data and compute the meta-step uses (one validation batch per K steps). Then test generalization: replay the learned implant trajectory on new seeds with `--freeze_from results/<run>_phi.pt`, so no meta-learning is involved.
4. **External RL on top of internal RL** (request 5): meta-objective = REINFORCE with the oracle reward on held-out samples after K internal-RL writes (gradient flows into `phi` through the registers), instead of held-out cross-entropy.
5. Plots: test exact match vs steps for each method, and the trajectories of the learned implant parameters (effective learning rate per register, momentum, Adam-mix).

Known gotchas: the meta-gradient was NaN until `sqrt(vhat)` became `sqrt(vhat + 1e-20)`. The derivative of sqrt at 0 is infinite for embedding rows that never get gradient, and the init stays exact because Adam-mix starts at 0. Divergence shows up as NaN because softmax has no max-subtraction. `gpos` needs a tiny meta step size because of its 1/(B·11) scale; `cotrain.py` sets per-group step sizes.
