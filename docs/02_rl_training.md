# Fused Evolution Strategies on the megakernel: RL training throughput + stress tests

Goal: DroneReachPos -- start at hover (z=1), fly to a random target, reward = -mean distance/step
(+ floor-crash penalty). One block = one ES policy (perturbed params in shared mem); one thread =
one episode, running the WHOLE episode in registers: policy(obs) -> attitude cmd held for
`ctrl_every` physics steps -> Mellinger + first-principles step -> accumulate return. OpenAI-ES
(antithetic, centered-rank, Adam) update on the host. Source: `es.cu`. Build: `nvcc --use_fast_math -DHID=H`.

## Convergence (linear policy, 262K worlds = P2048 x E128, T=500, 50Hz control)

| gen  | wall  | mean return | note |
|-----:|------:|------------:|------|
| 0    | 0.0s  | -0.574      | ~hover at start (does nothing) |
| 100  | 0.2s  | -0.392      | |
| 400  | 0.7s  | -0.299      | ~90% of final |
| 1000 | 1.8s  | -0.282      | plateau (linear-policy capacity) |
| 1500 | 2.7s  | -0.279      | 1.97e11 env-steps total |

Converges to a flies-toward-and-hovers policy in ~0.7s wall-clock (400 gens, ~5e10 env-steps).
The -0.28 plateau is the LINEAR policy's honest ceiling (pure P+D, no integral -> steady-state
offset). Headline: because the sim runs at ~72 G env-steps/s during training, ES chews through
50 billion env-steps in under a second, so a simple task converges in seconds.

## Stress axis 1: policy size (in-register MLP). P1024 x E128, T300, 50Hz, 150 gens

| policy   | registers | spill | train throughput | vs linear |
|----------|----------:|------:|-----------------:|----------:|
| linear   | 63        | 0     | 53.3 G steps/s   | 1.0x  |
| MLP-16   | 82        | 0     | 23.5 G steps/s   | 0.44x |
| MLP-64   | 136       | 0     | 7.4 G steps/s    | 0.14x |
| MLP-256  | 255 (max) | 1216B | 1.8 G steps/s    | 0.03x |

The fused-in-kernel policy is optimal only for TINY nets. As HID grows: more policy FLOP, occupancy
collapses (63->255 regs => 1024->257 threads/SM), and at HID=256 it SPILLS to local memory. 30x
throughput loss linear->MLP-256. This is the architectural wall: past ~MLP-64 you should move the
policy OUT of the megakernel into a batched tensor-core GEMM (separate kernel) -- that crossover
is exactly where the "fuse everything in registers" idea stops paying off.

## Stress axis 2: control frequency (physics fixed 500Hz). 131K worlds

| control          | linear G/s | MLP-64 G/s |
|-----------------:|-----------:|-----------:|
| 500 Hz (every step) | 44.9    | 4.9 |
| 100 Hz           | 43.3       | 7.1 |
| 50 Hz            | 52.5       | 7.5 |
| 10 Hz            | 54.2       | 7.8 |

Fusion benefit (more physics steps per policy call) scales with POLICY COST: only 1.2x for the
~free linear policy (physics dominates regardless), but 1.6x for MLP-64, saturating ~50Hz. High
control rate is what erodes the megakernel's register-residency win -- and only when the policy
is expensive enough to notice.

## Stress axis 3: world / population count. linear, E64, T300, 50Hz

| population | worlds    | train throughput |
|-----------:|----------:|-----------------:|
| 16         | 1 024     | 2.7 G steps/s    |
| 256        | 16 384    | 26.2 G steps/s   |
| 1 024      | 65 536    | 38.2 G steps/s   |
| 4 096      | 262 144   | 42.4 G steps/s (peak) |
| 16 384     | 1 048 576 | 39.3 G steps/s (host-loop bound) |

Scales with batch up to ~262K worlds, then DROPS at 1M: the serial host-side ES machinery
(generate P x D perturbations + centered-rank sort + memcpy per generation) overtakes the GPU.
At large population the bottleneck is the CPU optimizer loop, not the sim.

## Takeaways

- RL training sustains ~40-72 G env-steps/s, vs ~124 G/s pure constant-action sim. The ~2x gap is
  (a) policy+obs+reward now in the loop, (b) the serial host ES loop between GPU launches,
  (c) register pressure from the in-kernel policy lowering occupancy.
- The fused-policy megakernel is the right architecture ONLY for tiny policies (<=~MLP-64) at high
  batch; beyond that, move the policy to a tensor-core GEMM and/or push the ES update onto the GPU.
- "How fast does it converge": seconds. A linear reach policy is ~solved in <1s of wall-clock
  because the throughput turns 50 billion env-steps into one second of training.
- Throughput axes are not independent: control-frequency and policy-size both bite hardest when the
  other is large (a big policy called every physics step is the worst case).

## Tested: policy activations in SRAM (shared) instead of registers

Hypothesis: putting the NN in shared memory lets it be bigger / faster at the block level.
Result on THIS GPU (RTX PRO 6000 Blackwell): NO. Measured.

Hardware fact: max dynamic shared memory per block = 101376 B (~99 KB) on sm_120 (NOT Hopper's
228 KB). The register file is 256 KB/SM. So shared mem here is SMALLER than the register budget.

| HID  | register: regs / throughput | SRAM: max E / throughput |
|-----:|----------------------------:|-------------------------:|
| 64   | 136 regs / 7.12 G/s         | E<=128 / 6.91 G/s (slightly slower) |
| 256  | 255 regs +spill / 1.77 G/s  | E<=64 (E128 needs 148KB > 99KB) / 0.83 G/s |
| 1024 | impossible                  | E<=7 worlds/block / 0.024 G/s (dead) |

With SRAM, registers stay flat at ~64 (no spill even at HID=1024) -- but throughput does NOT improve
and the policy does NOT get to be bigger. Why: a per-thread-per-world policy must hold each world's
HID activations on-chip between layer 1 and layer 2. That storage is worlds*hidden, and on-chip
capacity (~256 KB regs OR ~99 KB shared per SM) is fixed -- so the wall is the same, and shared is
actually tighter here (E must halve at HID=256, collapses to E=7 at HID=1024).

The real lever is to NOT materialize all per-world activations at once: a tiled/cooperative GEMM
(tensor cores: WMMA or cuBLAS) streams tiles and never holds the full worlds*hidden on chip. That
is the only way past the wall -- confirming the plan: tensor-core GEMM for the policy, CUDA-core
megakernel for the sim. The strongest form is an in-kernel block-resident WMMA GEMM (weights in
shared, tensor cores) fused with the per-thread sim: shared-weights + tensor cores + no
kernel-boundary HBM round-trips.

## Hybrid: tensor-core policy GEMM (cuBLAS / cuBLASLt) + CUDA-core sim megakernel

Architecture: state/obs/act in global; per control step the policy (MLP OBS->H->H->ACT) is 3 GEMMs
on tensor cores (TF32), then sim_kernel runs ctrl_every physics substeps on CUDA cores. Source:
`hybrid.cu`. Tensor cores CONFIRMED engaged: the H->H GEMM is `cutlass_80_tensorop_s1688gemm` (TF32
m16n8k8) at 83% tensor-pipe utilization.

### cuBLAS vs cuBLASLt -- essentially identical (N=262144, ctrl=10, T=300)

| HID  | cuBLAS  | cuBLASLt |
|-----:|--------:|---------:|
| 64   | 11.10   | 10.94    |
| 256  | 1.58    | 1.54     |
| 1024 | 0.30    | 0.32     |

Within ~3%. cuBLAS marginally ahead at small HID, cuBLASLt marginally ahead at HID=1024 (better
big-GEMM heuristics + fused bias epilogue). Library choice is NOT the lever here.

### Throughput vs policy size (cuBLAS, ce=10) -- the O(H^2) cost

| policy (2 hidden) | hybrid G/s | fused-in-kernel (1 hidden) |
|------------------:|-----------:|---------------------------:|
| MLP-16            | 17.5 (floor) | -- |
| MLP-64            | 11.1       | 7.4 (1-hidden) |
| MLP-256           | 1.6        | 1.8 (1-hidden, spills) |
| MLP-1024          | 0.30       | impossible |
| MLP-4096          | 0.034      | impossible |

The hybrid SCALES to arbitrarily large policies (MLP-4096 runs; tensor cores absorb it) where the
fused approach cannot run at all. Throughput falls ~quadratically because the H->H GEMM is genuinely
O(N*H^2) FLOP -- no architecture makes a 4096x4096 net free; the tensor cores just run it efficiently.

### The sim-fragmentation tax (the catch)

Hybrid FLOOR is ~17.5 G/s even for a tiny policy -- vs pure constant-action sim 124 G/s and
fused-linear 53 G/s. Moving the policy into a separate kernel forces per-control-step launches, so
the sim runs in ce-substep chunks (state reloaded from global each control step) instead of one
episode-long register-resident megakernel. That fragmentation + launch overhead is the price.

### Control frequency is the dominant hybrid knob (HID=256)

| control            | G/s  |
|-------------------:|-----:|
| 500 Hz (ce=1)      | 0.15 |
| 100 Hz (ce=5)      | 0.84 |
| 50 Hz  (ce=10)     | 1.74 |
| 25 Hz  (ce=25)     | 4.31 |
| 10 Hz  (ce=50)     | 7.73 |

50x from ce=1 to ce=50: lower control rate amortizes the policy GEMM over more physics steps AND
fuses more sim per launch. The hybrid wants LOW control frequency.

### Verdict / where each architecture wins

- Tiny policy at high control rate -> FUSED-in-register wins (53 G/s vs hybrid 17.5). The register
  megakernel keeps the whole episode on-chip; no launch/fragmentation tax.
- Large policy (>~MLP-256) OR low control rate -> HYBRID wins. It is the ONLY option for big nets,
  and at low control frequency it amortizes the GEMM and recovers most of the sim throughput.
- cuBLAS vs cuBLASLt: pick either; identical here.
- Next lever to raise the hybrid floor: CUDA graphs (capture the rollout, kill per-launch overhead)
  and/or larger ce. The in-kernel WMMA megakernel would remove the kernel boundary entirely but is a
  much harder build; it only pays off for the tiny-policy/high-control-rate corner the fused kernel
  already owns, so the cuBLAS hybrid is the pragmatic choice for the big-policy regime.

## CUDA graphs on the hybrid: tried, ~neutral (the floor is not launch-bound)

Captured the whole control-step loop (cuBLAS GEMMs + bias/tanh + sim) as a CUDA graph and replayed it.

| HID  | N       | no-graph | graph |
|-----:|--------:|---------:|------:|
| 16   | 4 096   | 2.16     | 2.21  |
| 16   | 65 536  | 14.27    | 14.47 |
| 16   | 262 144 | 17.75    | 17.83 |
| 256  | 262 144 | 1.65     | 1.74  |
| 1024 | 262 144 | 0.30     | 0.31  |

Within ~5% everywhere -- graphs do NOT lift the ~17.5 G/s floor. Diagnosis: at these batch sizes the
async stream already lets the CPU race ahead and enqueue all launches, so CPU launch overhead is
hidden; the bottleneck is GPU-side -- a serial chain of ~6 short, data-dependent kernels per control
step (GEMM->tanh->GEMM->tanh->GEMM->sim), each with its own grid launch + occupancy ramp + tail that
cannot be amortized when the per-kernel work is small. Graphs cut CPU launch cost, which was not on
the critical path here, so they help ~0. (They would help a different regime: tiny N with thousands
of micro-launches that the CPU can't keep up with.)

The real levers for the hybrid floor are therefore:
1. Lower control frequency (bigger ctrl_every) -- measured: 1.74 -> 7.73 G/s going 50Hz -> 10Hz at
   HID=256, because the sim fuses more substeps per launch and the policy runs less often.
2. Full in-kernel fusion (one persistent kernel, in-kernel WMMA GEMM, no kernel boundaries) -- the
   only way to recover the 124 G/s register-resident sim throughput while keeping a policy in the
   loop. But that only matters in the tiny-policy / high-control-rate corner, which the fused-register
   megakernel already wins outright -- so for the big-policy regime the cuBLAS hybrid (at low control
   frequency) is the pragmatic answer, and CUDA graphs add nothing.

## Does lowering control frequency hurt performance / training? (it mostly doesn't, and here's why)

The throughput lever was "fire the policy less often." That is only useful if the policy can still
fly. Measured it. Physics = 500 Hz always; the Mellinger ATTITUDE controller runs every physics step
(inner loop). The policy is the OUTER position loop and only sets the attitude/thrust setpoint.

### Converged return vs control frequency (linear policy, 1 s episodes)

| control | static reach | 1 Hz moving target | 6 Hz wind gust (0.1-0.25 N) |
|--------:|-------------:|-------------------:|----------------------------:|
| 500 Hz  | -0.2854      | -0.5248            | -0.2824 |
| 100 Hz  | -0.2856      | -0.5251            | -0.2826 |
| 50 Hz   | -0.2859      | -0.5254            | -0.2828 |
| 25 Hz   | -0.2863      | -0.5266            | -0.2831 |
| 10 Hz   | -0.2888      | -0.5323            | -0.2844 |
| 5 Hz    | -0.2919      | -0.5352            | -0.2880 |

Essentially FLAT from 500 Hz down to ~10-25 Hz (<=1.4% loss at 10 Hz); only ~2% loss at 5 Hz.

### Why low frequency is fine (physics, not luck)

- Hierarchy: the 500 Hz inner attitude loop does the stabilization. The policy only re-plans position,
  whose dynamics are inherently low-bandwidth (~1-4 Hz). Real drones run attitude at 0.5-1 kHz and
  position at 50-100 Hz for exactly this reason.
- A drone is a double integrator, so high-frequency force disturbances are attenuated by inertia
  (~1/omega^2). A 6 Hz, 0.2 N gust displaces the drone only ~4 mm regardless of control rate -- the
  policy barely needs to react. (Why the gust test stayed flat.)
- Rule of thumb: control rate only needs ~5-10x the task's reference/disturbance bandwidth. For
  position control that is low. A 4 Hz target stayed flat too -- but for the opposite reason: it
  exceeds the drone's PHYSICAL tracking bandwidth, so all rates fail equally (return -0.62 everywhere).

### Training stability: unaffected

500 Hz vs 10 Hz training curves are nearly identical at every checkpoint:

| gen | 500 Hz | 10 Hz |
|----:|-------:|------:|
| 30  | -0.484 | -0.486 |
| 80  | -0.396 | -0.398 |
| 200 | -0.331 | -0.336 |
| 400 | -0.294 | -0.298 |
| 590 | -0.287 | -0.289 |

Same convergence speed, smoothness, and final value (~0.6 s wall-clock both). ES optimizes
whole-episode return; control rate does not change the landscape. No instability at any frequency.
(If anything 10 Hz trains marginally FASTER in wall-clock: fewer policy calls -> more sim throughput.)

### Sim-to-real

This hierarchical setup IS the standard real-drone stack: onboard attitude control at 0.5-1 kHz,
offboard/policy position setpoints at 50-100 Hz. So a policy trained here at 25-50 Hz maps cleanly to
real hardware, and low control rate is sim-to-real FRIENDLY (less sensitive to comms latency / loop
jitter). Caveat: this relies on the inner attitude loop EXISTING on the real platform. An end-to-end
policy that outputs motor commands directly would NOT tolerate low frequency (the bare drone is
unstable on a ~20 ms timescale) and would also suffer from unmodeled actuator/sensor delay -- there,
high rate is mandatory.

### Bottom line for the architecture

Performance is flat down to ~10-25 Hz, so you can run an EXPENSIVE (big) policy at low control rate
with negligible control loss -- which is exactly where the tensor-core hybrid throughput improves most
(HID=256: 1.74 -> 7.73 G/s going 50 Hz -> 10 Hz). The throughput lever is largely FREE for normal
drone tasks. It is NOT free for high-bandwidth/aggressive control or end-to-end motor policies.

## What task does the policy actually converge to? (rolled out and inspected)

The return (-0.28) is only mean negative distance -- it does not say whether the drone reaches.
So I rolled out the trained mean policy and recorded trajectories. It learns a genuine
point-to-point GO-TO-TARGET-AND-HOVER position controller:

- Starts at hover (0,0,1), flies toward an arbitrary target (any direction), reaches it by ~0.6-0.8 s,
  and holds within a few cm with a tiny settle oscillation.
- In-distribution targets: mean FINAL distance = 3.9 cm. Examples (final error):
  tgt (+0.09,-0.03,1.31) -> 16 mm; (-0.56,+0.05,1.29) -> 52 mm; (-0.53,-0.11,0.70) -> 13 mm.
- Out-of-distribution (novel + wider targets it never trained on): mean FINAL = 5.3 cm. It still
  reaches each one; only the farthest (0.83 m) leaves a ~14 cm residual (edge of tilt authority in a
  1 s episode). So it is a real feedback law, NOT target memorization -- guaranteed anyway by the
  52-parameter linear structure (action = W . [rel_pos, vel, body-up, ang_vel], a learned PD/LQR-type
  position controller).

Why the return is -0.28 despite ~4 cm final error: the episode-mean distance is dominated by the
unavoidable ~0.6 s transit (averaging 0.5 m -> 0 during the approach), while the hold phase
contributes ~0. The return undersells the controller; final tracking is centimetre-level.

So "it converges" = it learns to fly to wherever the target is and station-keep there, and the same
holds across control frequencies (the trajectories at 10 Hz vs 500 Hz are nearly identical).

## GPU-resident ES (removing the serial host loop)

The host-side ES update (perturbation gen + rank-sort + Adam + param memcpy, CPU, serial between
kernel launches) plateaued training at ~37 G/s past 262K worlds. Moved it entirely onto the GPU:
- Counter-based RNG (Philox-style hash, es_eps(gen,j,k)): perturbations generated on-the-fly in the
  eval kernel and REGENERATED identically in the update kernel -> zero storage, no host RNG, no
  param memcpy.
- eval kernel block-reduces E episodes -> fitness[p] on device.
- rankk kernel: centered-rank (O(P^2) count, fine to P~65536).
- updatek kernel: ES gradient + Adam per param dim, regenerating eps. theta/m/v stay on device.
- Host now only launches 3 kernels/gen (+ a tiny fitness copy every 10 gens for logging).

Source: es_gpu.cu (es.cu + make_gpu.py). Converges identically (-0.574 -> -0.30, same as host).

### Training throughput: host-loop vs GPU-resident (linear, E64 T300 ctrl10)

| worlds   | host-loop | GPU-resident | speedup |
|---------:|----------:|-------------:|--------:|
| 16 384   | 11.3      | 34.0         | 3.0x |
| 65 536   | 26.5      | 63.0         | 2.4x |
| 262 144  | 36.9      | 68.0         | 1.8x |
| 1 048 576| 37.0      | 69.8         | 1.9x |
| 4 194 304| 36.7      | 70.1         | 1.9x |

Host loop PLATEAUS at ~37 G/s (CPU optimizer bound); GPU-resident climbs to ~70 G/s and holds.
Remaining gap to env-only (~124 G/s) is the actual RL work (policy + obs + reward + ES update),
which is fundamental, not host overhead. Next limit: rankk is O(P^2) -> swap for a sort at P>~65536.
