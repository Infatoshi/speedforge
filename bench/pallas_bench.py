import time, numpy as np, jax, sys
sys.path.insert(0,"/home/infatoshi/cuda/crazyflow-mega")
from pallas_step import make_arrs, pallas_steps, xla_steps
import crazyflow; from crazyflow.sim import Sim
def tm(fn, reps=10):
    jax.block_until_ready(fn())
    t=time.perf_counter()
    for _ in range(reps): r=fn()
    jax.block_until_ready(r); return (time.perf_counter()-t)/reps
K=200
for N in [262144, 1048576]:
    arrs=make_arrs(N)
    tp=tm(lambda: pallas_steps(arrs,K)); tx=tm(lambda: xla_steps(arrs,K))
    sim=Sim(n_worlds=N,n_drones=1,physics="first_principles",control="rotor_vel",device="gpu")
    cj=jax.numpy.asarray(np.full((N,1,4),17000.0,np.float32))
    sim.rotor_vel_control(cj)
    def cf_fused():   # crazyflow native, ONE call, internal lax.scan (held cmd)
        sim.step(K); return sim.data
    tcf=tm(cf_fused, reps=4)
    sps=lambda t: N*K/t/1e9
    print(f"N={N}: Pallas-fused={sps(tp):.1f} | XLA-scan(clean body)={sps(tx):.1f} | crazyflow sim.step(K)={sps(tcf):.2f}  [G steps/s]")
