"""speedforge.pallas -- fused single-kernel forward rollout via Pallas/Triton.

Fuses the whole step + an inner substep loop into ONE GPU kernel (state resident across substeps).
~80x crazyflow on the dynamics step; forward-only (no autodiff -- use physics.rollout_xla for grads).
Each of the 17 state components is its own [N] array (Triton has no in-kernel slice; needs pow2 dims)."""
from __future__ import annotations
import functools, jax, jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pt
from .physics import body, split, STATE_DIM

def _kernel(*refs, n_steps):
    ins=refs[:21]; outs=refs[21:]
    c=tuple(r[...] for r in ins[:17]); cmd=tuple(r[...] for r in ins[17:21])
    c=jax.lax.fori_loop(0,n_steps,lambda i,st: body(st,cmd), c)
    for o,v in zip(outs,c): o[...]=v

@functools.partial(jax.jit, static_argnums=(1,2))
def _raw(arrs, n_steps, block):   # requires len % block == 0
    N=arrs[0].shape[0]; spec=pl.BlockSpec((block,),lambda i:(i,))
    return pl.pallas_call(functools.partial(_kernel,n_steps=n_steps),
        grid=(N//block,), in_specs=[spec]*21, out_specs=[spec]*17,
        out_shape=[jax.ShapeDtypeStruct((N,),jnp.float32)]*17,
        compiler_params=pt.CompilerParams())(*arrs)

def rollout_pallas(state, cmd, n_steps, block=256):
    """Fused forward rollout. state [N,17], cmd [N,4] (held). Returns [N,17].
    Pads N to a full tile (Triton partial tiles are unmasked here) then slices back."""
    comps=[state[...,i] for i in range(STATE_DIM)]+[cmd[...,i] for i in range(4)]
    N=state.shape[0]; P=((N+block-1)//block)*block; pad=P-N
    if pad:
        comps=[jnp.concatenate([a, jnp.full((pad,),1.0 if i==6 else 0.0,a.dtype)])
               for i,a in enumerate(comps)]
    out=_raw([jnp.asarray(a) for a in comps], n_steps, block)
    return jnp.stack([o[:N] for o in out], -1)
