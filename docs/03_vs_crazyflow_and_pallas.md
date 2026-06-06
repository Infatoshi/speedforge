# Where our work uniquely contributes vs the crazyflow paper

Source: thedroneforge.com writeup of crazyflow (learnsyslab). Their headline claims: ~700 M sim
steps/s @ 1 M worlds (RTX 4090), 900 M @ 4.2 M; 9 M gradients/s (1 M envs x 10 steps); 350 k depth
frames/s; 500 k MPPI trajectories @ 50 Hz; sim-to-real 10.7 mm Lissajous; BPTT tracking 8.7 mm in
1.56 s; throw-recovery policy trained in 0.38 s. Differentiability + sim-to-real + ecosystem are the
pitch ("high-volume simulation, analytical gradients, real-drone transfer as one workflow").

## Same-hardware head-to-head (our RTX PRO 6000 Blackwell, their first_principles model)

| worlds   | their JAX sim (real) | our CUDA megakernel | speedup |
|---------:|---------------------:|--------------------:|--------:|
| 262 144  | 0.74 G steps/s       | 133 G steps/s       | ~180x   |
| 1 048 576| 0.91 G steps/s       | 147 G (burst) / 124 (60s sustained) | ~135-160x |

Their 4090 numbers (0.7-0.9 G/s) match what we measure for their JAX on this bigger GPU (0.9 G/s),
so the architecture speedup is hardware-controlled: ~2 orders of magnitude on the SAME GPU.

## Contribution 1: the forward-sim hot path has ~2 orders of magnitude of headroom over XLA

Their paper credits XLA fusion for a "tighter execution path." Our ncu analysis shows XLA does NOT
fuse the step into one kernel: it emits ~20 separate kernels that round-trip the state through HBM
at ~50% memory coalescing, so the step is HBM-bandwidth bound (88% DRAM, 9-19% SM). A hand-fused
CUDA megakernel keeps each world's state in registers across the whole rollout (one load/store) and
inverts this to compute-bound (2.5% DRAM, 84% SM). Validated bit-faithful to their f32 sim (position
to the float noise floor; residual is only the clip_floor_pos contact discontinuity). This is the
single biggest result: their core value prop (volume) has ~130-180x left on the table.

## Contribution 2: a roofline that is actionable even inside JAX

We can tell them exactly where their throughput comes from and how to claw some back without leaving
JAX:
- State layout (n_worlds,1,3)/(...,1,4) -> per-world records are 12/16 B, misaligned to 32 B sectors
  -> ~50% coalescing (half of HBM bandwidth wasted). Restructure to SoA-of-float4.
- A 128 MB L2 cliff at ~262 K worlds explains their per-world-cost knee (why throughput stops scaling
  cleanly past ~262 K) -- it is the L2 capacity, not a soft effect.
- A single fused step kernel via Pallas / XLA custom-call would capture much of the 130x while staying
  in their stack and keeping differentiability for the smooth parts.

## Contribution 3: fast sampling-based control -- complementary to their gradients

Their flagship is differentiability (BPTT, 9 M grad/s, 8.7 mm tracking in 1.56 s, throw-recovery in
0.38 s). Analytical gradients are excellent for SMOOTH dynamics but are biased/ill-defined through
CONTACT and non-smooth events -- and crazyflow HAS them: clip_floor_pos is a hard discontinuity
(pz<-0.001 -> velocity zeroed) that we hit directly; collisions are worse. For contact-rich /
discontinuous-reward / non-smooth tasks, sampling methods (ES, MPPI, CEM) are the right tool and our
megakernel makes them ~100x cheaper. We showed gradient-free ES converging a GENERALIZING (validated
out-of-distribution, cm-level) reach-and-hover controller in ~0.7 s wall-clock at 40-72 G env-steps/s.
This extends their "500 k MPPI trajectories" by 1-2 orders and covers exactly the regime their
gradients struggle with. Partition: gradients (theirs) for smooth tasks, fast sampling (ours) for
non-smooth/contact -- not competing, complementary.

## Contribution 4: RL-at-scale architecture map (where to put the policy + control-frequency is ~free)

For massive-batch policy training we mapped the policy-placement design space, which their paper does
not cover:
- Register-fused-in-kernel policy: best for tiny nets (<=~MLP-64) at high control rate; collapses
  (occupancy + register spill) past that.
- Tensor-core GEMM hybrid (cuBLAS ~= cuBLASLt, ~3% apart; tensor cores at 83% on the H->H GEMM):
  the only option for big policies; throughput is O(N*H^2). CUDA graphs do not help (GPU-bound on a
  dependency chain, not launch-bound).
- Outer-loop control frequency can drop to 10-25 Hz with <=1.5% performance loss and ZERO
  training-stability cost, because the 500 Hz inner Mellinger loop stabilizes -- so a big policy can
  run cheaply and at sim-to-real-friendly rates (matches real Crazyflie: onboard attitude 0.5-1 kHz,
  offboard position 50-100 Hz).

## Where crazyflow clearly leads (honest scoping)

- Analytical gradients / differentiability -- we are forward-only. Major feature we do not have.
- Real sim-to-real validation (10.7 mm on hardware) -- we validated against their sim, not real flight.
- Breadth: MJX collisions, depth rendering, multiple drone models, Gymnasium, firmware/SciPy
  contributions, a maintained ecosystem. We did one model (first_principles) + one controller
  (Mellinger attitude) for cf2x_L250.

## The honest bottom line / concrete next step

We do not replace crazyflow. We demonstrate (a) the forward-sim hot path has ~130-180x of same-GPU
headroom over the XLA backend, with a concrete roofline for capturing it, and (b) at that throughput,
sampling-based control becomes cheap enough to own the non-smooth/contact regime where their
differentiable path is weakest. Both map onto their stated "high-leverage additions" and their
"ecosystems live on examples/community" framing. Natural contribution forms: an optional fused
CUDA/Pallas backend for the hot step (PR/collab), and a fast-sampling-control (ES/MPPI/CEM) benchmark
+ recipe. Caveat: the megakernel is a first_principles+Mellinger proof-of-concept; generalizing to all
physics modes, MJX, and differentiability is real work -- the headroom is proven, productizing it is not free.

## Pallas fused-step prototype (stays in JAX, targets the 130x) -- RESULT

Built a Pallas kernel that fuses the whole first_principles step (rotor dynamics -> forces/torques ->
Newton-Euler -> euler integrate -> floor clip) into ONE GPU kernel, with state resident across an
inner substep loop. Source: `pallas_step.py`. Validated bit-faithful vs crazyflow's own sim
(rotor_vel control mode): pos max_abs 2.9e-4 over 200 steps (same float-noise residual as the CUDA
megakernel).

Backend notes (Blackwell sm_120, CUDA 13): the default Mosaic GPU backend is too restrictive
(no in-kernel array slicing; 16-byte TMA stride requirement). The Triton backend works but needs
power-of-2 array dims and cannot lower `lax.slice` inside the loop -> the working pattern is to pass
each of the 17 state components as its own [N] array and carry a flat scalar tuple through
`lax.fori_loop` (no in-kernel slicing). `compiler_params=pl.triton.CompilerParams()` selects Triton.

### Throughput, same Blackwell, rotor_vel dynamics, K=200 (G steps/s)

| N        | crazyflow sim.step(K) | clean-JAX body (XLA scan) | Pallas fused |
|---------:|----------------------:|--------------------------:|-------------:|
| 262 144  | 4.87                  | 37.3 (~8x)                | 151 (~31x)   |
| 1 048 576| 2.15                  | 42.3 (~20x)               | 172 (~80x)   |

The Pallas fused kernel matches our hand-written CUDA megakernel (172 vs ~147 G/s; Pallas is on the
lighter rotor_vel step, no Mellinger controller) -- i.e. the megakernel win is reachable WITHOUT
writing CUDA, in JAX.

### The win decomposes into two upstreamable tiers

1. ~8-20x from a CLEANER JAX FORMULATION ALONE (no Pallas): direct quaternion math instead of
   scipy `Rotation`, component-wise scalars instead of the (N,1,3) layout, no scatter (.at[].set),
   and a single fused body instead of crazyflow's per-step pipeline + bookkeeping. This stays in pure
   JAX and is FULLY DIFFERENTIABLE (jax.grad through the body works) -- it keeps BPTT. Pure upstream PR.
2. ~4x more from PALLAS fusing the step into one kernel (removing inter-kernel HBM round-trips).
   jax.grad does NOT auto-flow through a Pallas kernel (needs a custom_vjp backward kernel), so this
   tier is forward-only as prototyped -- ideal for sampling control (MPPI/ES) and inference rollouts.

### Honest scope

- Prototype covers the rotor_vel DYNAMICS step; the full pipeline would add the Mellinger attitude
  controller (same approach, more code). The crazyflow baseline here is also rotor_vel, so the
  comparison is fair.
- Tier-2 differentiability needs a custom_vjp (a backward Pallas kernel) -- not done; Tier-1 is
  differentiable today.

### Recommended contribution to crazyflow

- Tier 1 first: rewrite the hot step in clean component-wise JAX (drop scipy Rotation / scatter /
  (N,1,3) layout). ~8-20x, fully differentiable, drop-in -- the single highest-leverage PR.
- Tier 2: an optional Pallas fused-step kernel for forward/sampling workloads (+~4x), with custom_vjp
  as a follow-up to restore gradients. Matches the CUDA megakernel without leaving JAX.
