"""Log-price grid aligned at spot, flat yield, European exercise."""
import numpy as np
from scipy.linalg import solve_banded
from . import price, Contract

def european_pde(s,k,t,r,q,v,call=True,n=200,steps=150,method="cn"):
    if min(s,k)<=0 or min(t,v)<0 or min(n,steps)<2 or n%2:
        raise ValueError("Positive inputs and even spatial grid required")
    if not t or not v:
        return price(Contract(s,k,t,r,q,v,call))
    weight={"explicit":0., "implicit":1., "cn":.5}[method]
    radius=max(1.,abs(np.log(k/s))+abs(r-q-.5*v*v)*t+8*v*np.sqrt(t))
    x=np.linspace(-radius,radius,n+1)
    spots=s*np.exp(x)
    sign=1 if call else -1
    u=np.maximum(sign*(spots-k),0.)
    h=2*radius/n
    drift=r-q-.5*v*v
    a=.5*(v*v/h**2-drift/h)
    b=-v*v/h**2-r
    c=.5*(v*v/h**2+drift/h)
    if min(a,c)<0: raise ValueError("Refine spatial mesh for drift-dominated coefficients")
    dt=t/steps
    if weight==0 and 1+dt*b<0: raise ValueError("Explicit stability condition failed")
    def advance(u,tau,dt,w):
        rhs=u[1:-1]+(1-w)*dt*(a*u[:-2]+b*u[1:-1]+c*u[2:])
        boundary=np.maximum(sign*(spots[[0,-1]]*np.exp(-q*tau)-k*np.exp(-r*tau)),0)
        rhs[0]+=w*dt*a*boundary[0]
        rhs[-1]+=w*dt*c*boundary[1]
        if w:
            band=np.empty((3,n-1))
            band[0,:]=-w*dt*c
            band[1,:]=1-w*dt*b
            band[2,:]=-w*dt*a
            rhs=solve_banded((1,1),band,rhs,check_finite=False)
        return np.r_[boundary[0],rhs,boundary[1]]
    for i in range(steps):
        if method=="cn" and i<2:
            u=advance(u,(i+.5)*dt,dt/2,1)
            u=advance(u,(i+1)*dt,dt/2,1)
        else:
            u=advance(u,(i+1)*dt,dt,weight)
    return float(u[n//2])
