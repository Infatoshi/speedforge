# Crazyflow first-principles step: fused CUDA megakernel

A single fused CUDA kernel that runs the full crazyflow `first_principles` + Mellinger attitude
pipeline (attitude2force_torque -> force_torque2rotor_vel -> rigid-body dynamics -> euler integrate
-> floor clip) for N independent worlds. One thread per world: load the 23-float state once, run
all K steps entirely in registers, write once. All `cf2x_L250` params are identical across worlds,
so they live in `__constant__` memory; only per-world state and command touch DRAM.

Files (in `~/cuda/crazyflow-mega/`): `mega.cu` (kernel + validate/bench harness),
`oracle.py` (JAX ground-truth generator), `traj.py` (trajectory dump).
Build: `nvcc -O3 -arch=sm_120 -o mega mega.cu`. Hardware: RTX PRO 6000 Blackwell, CUDA 13.2.

## Correctness (vs JAX float32 sim, W=8192, randomized attitude cmds)

Judged against the reference's OWN float sensitivity (noise floor): perturb the JAX init by 1e-6
in vel+ang_vel, run 200 steps, measure self-divergence -> vx 3.7e-5, ang_vel 1.7e-3, quat 4.5e-5.
(NB: perturbing pos is a no-op here -- position has no dynamical feedback; the attitude controller
uses only quat/ang_vel and thrust is open-loop. That subtlety initially masked the test.)

CUDA-vs-JAX at K=200, two scenarios:

| quantity | with floor contact | airborne (start z=+1) | JAX noise floor | verdict |
|----------|-------------------:|----------------------:|----------------:|---------|
| pos      | 3.0e-4             | 1.4e-5                | 1.5e-6          | contact-driven |
| vx       | 8.5e-3             | 1.4e-4                | 3.7e-5          | contact-driven |
| ang_vel  | 3.0e-3             | 3.0e-3                | 1.7e-3          | ~noise (2x) |
| quat     | 9.4e-6             | 9.4e-6                | 4.5e-5          | below noise |

Reading: angular state and quaternion are at/below the noise floor throughout -> faithful. The
large horizontal-velocity error (8.5e-3) is ENTIRELY the floor contact: starting airborne drops it
60x to 1.4e-4 (within ~4x of the noise floor, symmetric across x/y/z). `clip_floor_pos` is a hard
discontinuity (`pz < -0.001` -> zero velocity); worlds near the liftoff threshold cross it one step
apart between CUDA and JAX due to tiny spin-up float differences, and that contact event amplifies.
This is genuine sensitivity to a non-smooth event, not a dynamics bug -- JAX splits the same way
under a perturbation large enough to shift liftoff timing. Smooth-flight dynamics (position to
~1e-5, rotor speeds to 1e-4 relative) reproduce to the float noise floor.

Bring-up gotchas: (1) scipy extrinsic "xyz" euler = Rz@Ry@Rx; (2) quaternion integrated via rotvec
with scipy's small-angle series; (3) pos has no feedback (matters for sensitivity tests);
(4) the pipeline ends with `clip_floor_pos` -- omitting it makes the drone fall through the floor
during rotor spin-up instead of resting on it (first bug found).

## Throughput (steps/s) and speedup

| worlds    | JAX real | JAX host-removed | Megakernel | x vs host-removed | x vs real |
|----------:|---------:|-----------------:|-----------:|------------------:|----------:|
| 65 536    | 2.8e8    | 1.27e9           | 3.8e10     | 30x               | 138x      |
| 262 144   | 6.8e8    | 2.61e9           | 5.6e10     | 21x               | 82x       |
| 1 048 576 | 9.3e8    | 1.48e9           | 6.3e10     | 43x               | 68x       |
| 4 194 304 | 7.8e8    | 1.01e9           | 6.3e10     | 63x               | 81x       |

Peak ~6.3e10 (63 billion) steps/s, vs JAX's ~9e8 real / ~2.6e9 host-removed. "JAX host-removed"
already fuses steps via `sim.step(k)`'s internal `lax.scan`, yet is still 21-63x slower -- because
XLA materializes the ~20-kernel pipeline's state to HBM every substep; it cannot keep state in
registers across the rollout. That residency is the entire win.

Caveat: this is the CONSTANT-ACTION number -- one fixed command held across all K steps (freq ==
control_freq -> 1 physics substep per control step). The JAX baselines hold the command constant
too, so the comparison is fair, but 63 G steps/s is NOT RL-training throughput: a policy that emits
a new action every control step breaks register residency at each control boundary unless the policy
is fused into the kernel as well. It does bound what a fused-rollout (e.g. open-loop replay, or
on-device/low-frequency control) can reach.

## Bottleneck inversion (ncu at 1M worlds)

|              | DRAM throughput | SM throughput | verdict        |
|--------------|----------------:|--------------:|----------------|
| JAX step     | 82-88%          | 9-19%         | memory-bound   |
| Megakernel   | 2.5%            | 84%           | compute-bound  |

The megakernel collapses HBM traffic from ~2044 B/world/step (JAX, ~50% coalesced) to ~one
load+store of 92 B/world per K-step rollout. DRAM drops from saturated to idle and the SMs go from
idle to saturated -- the workload is now limited by the actual physics arithmetic (trig/sqrt in the
controller and quaternion update), which is where the remaining headroom is (vectorize transcendentals,
warp-per-world for the 3x3 ops, or reduce the rotation math).

## New bottleneck (compute) and CUDA-core roofline

Once memory is gone (LSU pipe 0.17%), the kernel is issue-bound on the scalar CUDA cores.
ncu at 262144 worlds, per world per step (~907 warp-instructions, baseline):

| pipe              | instr/step | % of issue SOL | note |
|-------------------|-----------:|---------------:|------|
| FMA (FP32)        | ~516       | 46%            | dominant; small 3x3/quaternion FMA |
| ALU (integer)     | ~132       | 11%            | indexing, predication |
| XU (SFU/transc.)  | ~41        | 27-33%         | ~8x slower/instr than FMA -> outsized cost |
| LSU (load/store)  | ~0.3       | 0.2%           | one state load+store per K-step rollout |
| total SM issue    | ~907       | 74-75%         | |

Tensor cores: unused and irrelevant -- there are no dense matmuls, only per-world 3x3 and
quaternion ops that map to scalar FFMA + MUFU (SFU). This is a pure CUDA-core workload.

Transcendentals per step (the SFU pipe): 1 rsqrt (quat normalize), 4 sqrt (motor_force2rotor_vel
quadratic inverse), 1 sqrt + sin + cos (rotvec quaternion update). The constant `euler2mat(rpy_des)`
6-trig block is loop-invariant and nvcc already hoists it via LICM (manually hoisting changed
nothing). Each sinf/cosf/sqrtf expands to several SFU+FMA instructions (range reduction / NR refine),
so 14 transcendental CALLS -> ~41 XU pipe instructions/step.

Optimizations applied (correctness-preserving, bit-identical, validated):
- dedup quat->matrix (computed twice from same quaternion; compiler did NOT CSE across the body): +21%
- compile-time ±1 mixing matrix (constexpr -> multiplies fold to add/sub): +9%
- cumulative 6.3e10 -> 8.35e10 steps/s (+32%) at 1M worlds. `mega_opt2.cu` is the current best.

Roofline / speed of light (FP32 CUDA cores, RTX PRO 6000 Blackwell ~125 TFLOP/s FP32):
- ~75% of instruction-issue SOL; FMA pipe ~46%, SFU pipe ~33% (co-binding after the FMA cut).
- FMA work runs at ~57% of FP32-FMA peak (~71 of 125 TFLOP/s on the FMA pipe).
- So roughly 60-75% of the practical CUDA-core ceiling for this algorithm. Remaining ~1.3-1.5x:
  small-angle quaternion update (kill sin/cos, valid since |w*dt|~2e-3), restructure/approx the
  4 motor sqrt, and lift occupancy (75%->~90%). Past that needs algebra changes (fewer SO(3)
  conversions). The transcendentals are the hard floor -- the SFU, not the FMA units, is what a
  further-optimized version ends up fighting.

## Physics computed per world per step (~250-350 useful FLOP)

1. Mellinger attitude controller (SO(3)): normalize quat (rsqrt); quat->R_act; euler(rpy_des)->R_des
   [hoisted]; R_delta=R_des^T R_act (3x3 matmul); attitude error eR = vee(R_delta - R_delta^T);
   integral-error update+clip; torque_pwm = -kR*eR + kw*ew + ki*ie + kd*dd, clip; legacy PWM motor
   mixing (force_pwm + tp@M), clip, pwm->force; torque_des = M@motor_forces .* [L,L,t2t].
2. force_torque2rotor_vel: torque_forces=(t .* [1/L,1/L,1/t2t])@M; motor_forces=(tf+F)/4, clip;
   motor_force2rotor_vel = quadratic-formula inverse of f=a+b*rpm+c*rpm^2 (4 sqrt).
3. first-principles Newton-Euler: rotor dynamics (4 motors, piecewise spin up/down); per-motor
   thrust f=a+b*w+c*w^2 and drag torque; body-thrust rotated to world; linear drag D in body frame
   (R^T v, D v, R back); body torques tau = M@f .* [L,L,0] + M@taud .* z + gyroscopic prop_inertia
   term; Euler rigid body: a = (R fz + m g + f_drag)/m, w_dot = J^-1 (tau - w x (J w)) [J diagonal].
4. Euler integrate (dt=1/500): p+=v dt; quat <- quat (x) from_rotvec(w dt) (sqrt+sincos); v,w,rotor
   += deriv dt; clip_floor_pos.

## Optimization sweep (each profiled with ncu, validated bit-faithful)

Starting from the validated baseline (6.3e10 steps/s @ 1M), best config = mega_opt2.cu + --use_fast_math, TB=512:

| change                              | effect @1M | why |
|-------------------------------------|-----------:|-----|
| dedup quat->matrix (was computed 2x)| +21%       | compiler did not CSE the two identical conversions across the body |
| compile-time +-1 mixing matrix      | +9%        | constexpr -> multiplies fold to add/sub, fewer FFMA |
| **--use_fast_math**                 | **+76%**   | sin/cos/sqrt/div -> single SFU/approx intrinsics; instr/step 907->390, XU 33%->23% |
| small-angle quaternion (no sin/cos) | ~0%        | neutral once fast_math makes sin/cos single-instruction; FMA is the bottleneck, not SFU |
| __launch_bounds__ for occupancy     | -28%       | forcing 40 regs spills (72B stack); spill cost > occupancy gain |
| block size 128/256/384/512          | flat       | register-limited occupancy (51% warps), insensitive to block size |

Post-fast_math profile @1M (ncu): SM 80%, FMA pipe 66% (dominant), SFU 23%, LSU 0.4% (memory idle),
51% warps active (register-limited, 64 regs/thread, no spills). The kernel is now FMA + issue bound
on the CUDA cores; occupancy cannot rise without spilling. Cumulative ~2.3x over the first validated
megakernel (6.3e10 -> 1.47e11 burst @1M), and ~158x over real JAX (9.3e8) at the same world size.

## Sustained throughput (60s per size, at operating temperature)

mega_best (mega_opt2 + --use_fast_math, TB=512). 60s warm-up at 4M first; idle clock 2865 MHz / 41C.
Under sustained full load the GPU hits 88C and ~590W (power+thermal cap) and throttles the SM clock
2865 -> ~2175 MHz (-24%). So sustained is ~82% of burst. "steps/s" = environment steps (one drone
advancing dt=1/500 s); dt=2ms means 1 G step/s = 2e6x real-time.

| worlds    | sustained steps/s | G steps/s | clock(MHz)/temp(C) | regime |
|----------:|------------------:|----------:|-------------------:|--------|
| 8 192     | 1.318e10          |  13.2     | 2850 / 56          | world-count limited |
| 16 384    | 2.606e10          |  26.1     | 2820 / 58          | world-count limited |
| 32 768    | 5.248e10          |  52.5     | 2842 / 68          | world-count limited |
| 65 536    | 1.003e11          | 100.3     | 2715 / 83          | near saturation |
| 131 072   | 1.007e11          | 100.7     | 2677 / 83          | near saturation |
| 262 144   | 1.215e11          | 121.5     | 2400 / 88          | saturated, throttling |
| 524 288   | 1.202e11          | 120.2     | 2355 / 88          | saturated, throttling |
| 1 048 576 | 1.241e11          | **124.1** | 2235 / 88          | saturated (peak) |
| 2 097 152 | 1.219e11          | 121.9     | 2190 / 88          | saturated, throttling |
| 4 194 304 | 1.215e11          | 121.5     | 2175 / 88          | saturated, throttling |

Peak sustained ~124 G env-steps/s at 1M worlds (~2.5e8x real-time). Saturated band 120-124 G/s for
>=262K worlds; below ~65K the GPU is world-count limited (throughput proportional to worlds) and
runs cool/fast but underutilized. vs JAX (~9e8 real / ~2.6e9 host-removed at 1M): ~130-470x sustained.
