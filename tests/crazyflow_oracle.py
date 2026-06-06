"""Generate ground-truth trajectory from the JAX crazyflow sim for CUDA validation.

State layout per world (23 floats): pos[3] quat[4](xyzw) vel[3] ang_vel[3]
rotor_vel[4] r_int_error[3] last_ang_vel[3].
"""
import sys, numpy as np, jax, jax.numpy as jnp
import crazyflow
from crazyflow.sim import Sim

W = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
K = int(sys.argv[2]) if len(sys.argv) > 2 else 200
OUT = sys.argv[3] if len(sys.argv) > 3 else "/tmp/oracle"

sim = Sim(n_worlds=W, n_drones=1, physics="first_principles",
          control="attitude", device="gpu")
sim.reset()
jax.block_until_ready(sim.data)

rng = np.random.default_rng(0)
cmd = np.zeros((W, 4), np.float32)
cmd[:, 0] = rng.uniform(-0.3, 0.3, W)   # roll
cmd[:, 1] = rng.uniform(-0.3, 0.3, W)   # pitch
cmd[:, 2] = rng.uniform(-0.2, 0.2, W)   # yaw
cmd[:, 3] = rng.uniform(0.25, 0.40, W)  # thrust N
cmd_j = jnp.asarray(cmd.reshape(W, 1, 4))


def full_state(d):
    g = lambda k: np.asarray(getattr(d.states, k)).reshape(W, -1)
    ac = d.controls.attitude
    return np.concatenate([
        g("pos"), g("quat"), g("vel"), g("ang_vel"), g("rotor_vel"),
        np.asarray(ac.r_int_error).reshape(W, -1),
        np.asarray(ac.last_ang_vel).reshape(W, -1)], axis=1).astype(np.float32)


import os
z0 = float(os.environ.get("INIT_Z", "0"))
if z0 != 0:
    st = sim.data.states
    p = np.asarray(st.pos).copy(); p[..., 2] = z0
    sim.data = sim.data.replace(states=st.replace(pos=jnp.asarray(p)))
    jax.block_until_ready(sim.data)

init = full_state(sim.data)  # rest state

# Step 1 intermediates for debugging (world 0)
sim.attitude_control(cmd_j)
sim.step(1)
jax.block_until_ready(sim.data)
ft = np.asarray(sim.data.controls.force_torque.cmd).reshape(W, -1)  # [force, tx,ty,tz]
rv = np.asarray(sim.data.controls.rotor_vel).reshape(W, -1)         # rotor vel cmd
print("DEBUG world0 cmd:", cmd[0])
print("DEBUG after step1: force_torque cmd[0] =", ft[0])
print("DEBUG after step1: rotor_vel cmd[0]    =", rv[0])
print("DEBUG after step1: state[0] =", full_state(sim.data)[0])

# Continue to K total steps
for _ in range(K - 1):
    sim.attitude_control(cmd_j)
    sim.step(1)
jax.block_until_ready(sim.data)
ref = full_state(sim.data)
print(f"after {K} steps: pos[0]={ref[0,:3]} quat[0]={ref[0,3:7]} "
      f"vel[0]={ref[0,7:10]} angvel[0]={ref[0,10:13]}")
print("ref any nan:", np.isnan(ref).any(), " max|pos|:", np.abs(ref[:, :3]).max())

cmd.tofile(OUT + "_cmd.bin")
init.tofile(OUT + "_init.bin")
ref.tofile(OUT + "_ref.bin")
print(f"wrote {OUT}_cmd/init/ref.bin  W={W} K={K} state_dim={init.shape[1]}")
