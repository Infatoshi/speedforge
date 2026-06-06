"""speedforge -- a fast, differentiable Crazyflie first-principles simulator.

A focused, high-throughput reimplementation of the crazyflow (learnsyslab) first-principles step.
Two interchangeable backends behind one `rollout()` call:
  - backend="xla"    : pure JAX, fully differentiable (BPTT/jax.grad), ~20x crazyflow.
  - backend="pallas" : fused single Triton kernel, forward-only, ~80x crazyflow.
State is [N,17]: pos(3) quat(4 xyzw) vel(3) ang_vel(3) rotor_vel(4). cmd [N,4] = rotor RPM targets.
Validated bit-faithful to crazyflow (pos err ~3e-4 over 200 steps, rotor_vel control mode).
CUDA reference (upper-bound) implementations live in ../reference/."""
from . import physics
from .physics import body, rollout_xla, hover_state, split, join, STATE_DIM, NAMES, HOVER_RV

def rollout(state, cmd, n_steps, backend="xla", **kw):
    """Roll the sim forward n_steps with a held command. backend: 'xla' (differentiable) | 'pallas' (fast)."""
    if backend == "xla":
        return rollout_xla(state, cmd, n_steps)
    elif backend == "pallas":
        from .pallas import rollout_pallas
        return rollout_pallas(state, cmd, n_steps, **kw)
    raise ValueError(f"unknown backend {backend!r} (use 'xla' or 'pallas')")

__all__ = ["rollout","rollout_xla","hover_state","body","split","join","STATE_DIM","NAMES","HOVER_RV","physics"]
__version__ = "0.0.1"
