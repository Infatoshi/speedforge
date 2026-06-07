# speedforge

A fast, differentiable Crazyflie **first-principles** drone simulator — a focused, high-throughput
reimplementation of the [crazyflow](https://github.com/learnsyslab/crazyflow) (learnsyslab) physics
step, validated **bit-faithful** to it and **~20–180x faster** on the same GPU.

Two interchangeable backends behind one `rollout()`:

| backend | what | speed (1M worlds, RTX PRO 6000 Blackwell) | gradients |
|--------|------|-------------------------------------------|-----------|
| `xla` | pure JAX, `lax.scan` of a clean component-wise step | ~42 G env-steps/s (**~20x** crazyflow) | **yes** (BPTT / `jax.grad`) |
| `pallas` | one fused Triton kernel, state resident across substeps | ~172 G env-steps/s (**~80x** crazyflow) | no (forward-only) |

crazyflow's own fused `sim.step(K)` on the same machine: ~2.2 G/s. A hand-written CUDA megakernel
(in `reference/`) reaches the same ceiling (~124–147 G/s on the *full* step incl. attitude controller).

## Why JAX/Pallas (not CUDA)

Env-only, CUDA and Pallas are the same megakernel class. We bet on JAX/Pallas because it keeps
**differentiability** (crazyflow's flagship BPTT, via the `xla` backend), stays in the **JAX/Gymnasium
ecosystem**, is **portable** (Triton), and is **far less to maintain** than hand-CUDA. The CUDA
implementations are kept as a measured **upper bound / reference**, not the product.

## Quickstart

```python
import jax, speedforge as sf
state = sf.hover_state(1_000_000)                  # [N,17]: pos quat vel angvel rotor
cmd   = jax.numpy.full((1_000_000, 4), 17000.0)    # rotor RPM targets (held)
out   = sf.rollout(state, cmd, n_steps=200, backend="pallas")   # fast forward
# differentiable rollout (BPTT):
g = jax.grad(lambda s: sf.rollout(s, cmd, 20, backend="xla")[:,2].sum())(state)
```

## Layout

```
speedforge/        the JAX package (physics.py = differentiable core, pallas.py = fused kernel)
reference/         CUDA upper-bound kernels: full-step megakernel, GPU-resident ES, tensor-core hybrid
tests/             validation vs crazyflow (rotor_vel mode)
bench/             throughput benchmarks (xla vs pallas vs crazyflow)
docs/              the engineering story: megakernel roofline, RL training, vs-crazyflow analysis
```

## Validated vs prototype (honest status)

**Validated:** the first-principles dynamics step (rotor_vel control) — bit-faithful to crazyflow,
benchmarked xla/pallas/CUDA. GPU-resident Evolution-Strategies training (CUDA, `reference/`) converges
a generalizing reach-and-hover policy and sustains ~70 G env-steps/s.

**Roadmap (not yet built):**
- Port the **Mellinger attitude controller** into the Pallas/XLA step (currently dynamics-only; the
  CUDA megakernel has the full step). Needed for a full-step JAX↔CUDA apples-to-apples.
- A **JAX/Pallas training loop** (ES or BPTT) — training SPS is CUDA-only so far.
- `custom_vjp` backward Pallas kernel (to make the fast backend differentiable too).
- Other crazyflow physics modes, MJX collisions, Gymnasium env wrappers, multi-drone.

## Hardware / build

JAX 0.10+ with CUDA 12/13. Pallas backend uses the Triton lowering (`pl.triton.CompilerParams`);
on Blackwell sm_120 the Mosaic GPU backend is too restrictive (no in-kernel slice). CUDA reference:
`nvcc -O3 -arch=sm_120 --use_fast_math`.

## License & attribution

speedforge is released under the MIT License (see `LICENSE`).

It is an independent reimplementation of the first-principles physics step and Mellinger control
math from **[crazyflow](https://github.com/learnsyslab/crazyflow)** by Martin Schuck, Marcel Rath,
and the learnsyslab group (also MIT-licensed). Physical constants and the dynamics/controller
equations follow crazyflow and its `drone-models` / `drone-controllers` packages, and every result
here is validated bit-faithful against crazyflow's own simulator. All credit for the original model,
parameter identification, and sim-to-real validation belongs to that project; speedforge only
re-expresses the hot path for throughput and adds CUDA/Pallas backends. This repo is not affiliated
with or endorsed by the crazyflow authors.
