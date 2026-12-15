"""Continuous clock shift in the calibration graph. All times in seconds except x[:2]."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
def exp(v):
    return Rot.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(v.shape[:-1]+(3,3))
def log(R):
    return Rot.from_matrix(R.reshape(-1,3,3)).as_rotvec().reshape(R.shape[:-2]+(3,))
def mv(A,b):
    return (A@b[...,None])[...,0]
def tr(A):
    return A.swapaxes(-1,-2)
def skew(v):
    x,y,z=np.moveaxis(v,-1,0); o=x*0
    return np.stack([o,-z,y,z,o,-x,-y,x,o],-1).reshape(v.shape[:-1]+(3,3))
def sample(d,t):
    idx=np.searchsorted(d.u,t)
    h=(t-d.u[idx-1])/(d.u[idx]-d.u[idx-1])
    return tuple(y[idx-1]+h[...,None]*(y[idx]-y[idx-1]) for y in (d.gyro,d.acc))

def integrate(d,k,ti,bg,gain,N=30):
    # Evaluate each admissible step at N midpoints, also return the two half-tents
    # for accelerometer integration in the start and end IMU frames.
    delta=d.t[k+1]-d.t[k]; dt=delta/N
    u=(np.arange(N)+.5)/N
    t=d.t[k,None]+ti*.001+delta[:,None]*u
    g,a=sample(d,t)
    w=(g*gain-bg)*dt[:,None,None]
    half=exp(.5*w)
    total=np.broadcast_to(np.eye(3),(len(k),3,3))
    mid=np.empty_like(half)
    for i in range(N):
        mid[:,i]=total@half[:,i]
        total=mid[:,i]@half[:,i]
    a0=mv(mid,a)
    lo=(1.-u)/N; hi=u/N
    av=np.einsum('ijk,j->ik',a0,lo); bv=np.einsum('ijkl,j->ikl',mid,lo)
    av1=mv(tr(total),np.einsum('ijk,j->ik',a0,hi))
    bv1=tr(total)@np.einsum('ijkl,j->ikl',mid,hi)
    return total,av,bv,av1,bv1

def valid_steps(d):
    # A whole frame of guard on either side for ±15 ms shifts and interpolation.
    k=np.where(d.ok[:-3]&d.ok[1:-2]&d.ok[2:-1]&d.ok[3:])[0]+1
    lo=np.searchsorted(d.u,d.t[k]-.015)-1; hi=np.searchsorted(d.u,d.t[k+1]+.015)
    good=(d.u[lo]>=d.t[k-1])&(d.u[hi]<=d.t[k+2])
    return k[good]
def initialize(d,k):
    G=tr(d.R[k])@d.R[k+1]
    w=log(G)
    raw=log(integrate(d,k,0.,np.zeros(3),np.ones(3))[0])
    r0=Rot.align_vectors(w-w.mean(0),raw-raw.mean(0))[0].as_matrix()
    # Initial orientation/bias at zero time shift. The clocks start at zero.
    bg=np.median(raw-w@r0,axis=0)/d.dt
    return r0,bg
