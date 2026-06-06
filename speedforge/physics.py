"""speedforge.physics -- differentiable first-principles Crazyflie step (pure JAX / XLA).

This is the correctness reference and the differentiable path (jax.grad / BPTT work through it).
State is [..., 17]: pos(3) quat(4, xyzw) vel(3) ang_vel(3) rotor_vel(4). cmd is [...,4] (rotor RPM
targets in rotor_vel mode). Validated bit-faithful to crazyflow (pos err ~3e-4 over 200 steps)."""
from __future__ import annotations
import functools, numpy as np, jax, jax.numpy as jnp

# ---- cf2x_L250 constants ----
MASS=0.0319; L=0.03253; PROP_I=3.452e-8; GZ=-9.81; DT=1.0/500.0
Jx=1.68e-5; Jy=1.68e-5; Jz=2.98e-5; Jix=59523.81; Jiy=59523.81; Jiz=33557.047
B_T=-5.3821964e-7; C_T=2.4582930e-10; B_Q=1.4104541e-9; C_Q=1.4592584e-12
DRAGx=-0.01471782; DRAGy=-0.01471782; DRAGz=-0.01277641
RD0=7.3556237; RD3=2.4443862e-4; RPM2RAD=2*np.pi/60.0
STATE_DIM=17
NAMES=("px","py","pz","qx","qy","qz","qw","vx","vy","vz","wx","wy","wz","r0","r1","r2","r3")
HOVER_RV=18958.0  # per-rotor RPM for hover

def body(c, cmd):
    """One physics step on a tuple of 17 scalar/array components; cmd=(c0..c3). Fully differentiable."""
    px,py,pz,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz,r0,r1,r2,r3 = c
    c0,c1,c2,c3 = cmd
    inv=jax.lax.rsqrt(qx*qx+qy*qy+qz*qz+qw*qw); qx=qx*inv;qy=qy*inv;qz=qz*inv;qw=qw*inv
    rd=lambda cc,r: jnp.where(cc>r, RD0*(cc-r), RD3*(cc*cc-r*r))
    rvd0,rvd1,rvd2,rvd3=rd(c0,r0),rd(c1,r1),rd(c2,r2),rd(c3,r3)
    fm0=B_T*r0+C_T*r0*r0; fm1=B_T*r1+C_T*r1*r1; fm2=B_T*r2+C_T*r2*r2; fm3=B_T*r3+C_T*r3*r3
    tm0=B_Q*r0+C_Q*r0*r0; tm1=B_Q*r1+C_Q*r1*r1; tm2=B_Q*r2+C_Q*r2*r2; tm3=B_Q*r3+C_Q*r3*r3
    Ftot=fm0+fm1+fm2+fm3
    R00=1-2*(qy*qy+qz*qz); R01=2*(qx*qy-qz*qw); R02=2*(qx*qz+qy*qw)
    R10=2*(qx*qy+qz*qw);   R11=1-2*(qx*qx+qz*qz); R12=2*(qy*qz-qx*qw)
    R20=2*(qx*qz-qy*qw);   R21=2*(qy*qz+qx*qw);   R22=1-2*(qx*qx+qy*qy)
    fwx=R02*Ftot; fwy=R12*Ftot; fwz=R22*Ftot
    vbx=R00*vx+R10*vy+R20*vz; vby=R01*vx+R11*vy+R21*vz; vbz=R02*vx+R12*vy+R22*vz
    dbx=DRAGx*vbx; dby=DRAGy*vby; dbz=DRAGz*vbz
    fdx=R00*dbx+R01*dby+R02*dbz; fdy=R10*dbx+R11*dby+R12*dbz; fdz=R20*dbx+R21*dby+R22*dbz
    tt0=(-fm0-fm1+fm2+fm3)*L; tt1=(-fm0+fm1+fm2-fm3)*L; tdz=(-tm0+tm1-tm2+tm3)
    s_rv=(-r0+r1-r2+r3)*RPM2RAD; s_rvd=(-rvd0+rvd1-rvd2+rvd3)*RPM2RAD
    tx=tt0+PROP_I*(-wy*s_rv); ty=tt1+PROP_I*(-wx*s_rv); tz=tdz+PROP_I*s_rvd
    ax=(fwx+fdx)/MASS; ay=(fwy+fdy)/MASS; az=(fwz+fdz+GZ*MASS)/MASS
    tx=tx-(wy*(Jz*wz)-wz*(Jy*wy)); ty=ty-(wz*(Jx*wx)-wx*(Jz*wz)); tz=tz-(wx*(Jy*wy)-wy*(Jx*wx))
    awx=Jix*tx; awy=Jiy*ty; awz=Jiz*tz
    npx=px+vx*DT; npy=py+vy*DT; npz=pz+vz*DT
    vqx=wx*DT; vqy=wy*DT; vqz=wz*DT; n2=vqx*vqx+vqy*vqy+vqz*vqz; n=jnp.sqrt(n2)
    sm=n<1e-3; scale=jnp.where(sm,0.5-n2/48.0, jnp.sin(0.5*n)/jnp.where(sm,1.0,n)); dqw=jnp.cos(0.5*n)
    dqx=vqx*scale; dqy=vqy*scale; dqz=vqz*scale
    nqw=qw*dqw-qx*dqx-qy*dqy-qz*dqz; nqx=qw*dqx+qx*dqw+qy*dqz-qz*dqy
    nqy=qw*dqy-qx*dqz+qy*dqw+qz*dqx; nqz=qw*dqz+qx*dqy-qy*dqx+qz*dqw
    nvx=vx+ax*DT; nvy=vy+ay*DT; nvz=vz+az*DT; nwx=wx+awx*DT; nwy=wy+awy*DT; nwz=wz+awz*DT
    nr0=r0+rvd0*DT; nr1=r1+rvd1*DT; nr2=r2+rvd2*DT; nr3=r3+rvd3*DT
    clip=npz<-0.001; npz=jnp.where(clip,-0.001,npz); zz=jnp.where(clip,0.0,1.0)
    nvx=nvx*zz; nvy=nvy*zz; nvz=nvz*zz
    return (npx,npy,npz,nqx,nqy,nqz,nqw,nvx,nvy,nvz,nwx,nwy,nwz,nr0,nr1,nr2,nr3)

def split(state):   # [...,17] -> tuple of 17 [...]
    return tuple(state[...,i] for i in range(STATE_DIM))
def join(c):        # tuple of 17 [...] -> [...,17]
    return jnp.stack(c, -1)

@functools.partial(jax.jit, static_argnums=(2,))
def rollout_xla(state, cmd, n_steps):
    """Differentiable XLA rollout (lax.scan). state [N,17], cmd [N,4] (held). ~20x crazyflow, grads OK."""
    c=split(state); cm=tuple(cmd[...,i] for i in range(4))
    c=jax.lax.scan(lambda st,_:(body(st,cm),None), c, length=n_steps)[0]
    return join(c)

def hover_state(N):
    """[N,17] at origin, z=1, identity quat, hover rotor RPM."""
    s=np.zeros((N,STATE_DIM),np.float32); s[:,2]=1.0; s[:,6]=1.0; s[:,13:17]=HOVER_RV
    return jnp.asarray(s)
