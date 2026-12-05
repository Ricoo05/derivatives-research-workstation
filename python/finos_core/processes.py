import numpy as np

def paths(s,t,r,q,v,steps,count,seed,model="Heston",params=(2,.04,.3,-.7,.04)):
    if min(s,t,steps,count)<=0 or v<0: raise ValueError("Invalid process inputs")
    if model not in ("GBM","Heston"): raise ValueError("Unknown process")
    kappa,theta,xi,rho,v0=params
    if min(kappa,theta,xi,v0)<0 or abs(rho)>1: raise ValueError("Invalid variance process")
    rng=np.random.default_rng(seed)
    dt=t/steps
    spot=np.empty((steps+1,count))
    variance=np.empty_like(spot)
    spot[0]=s
    raw=np.full(count,v0 if model=="Heston" else v*v)
    variance[0]=raw
    for j in range(steps):
        z=rng.standard_normal(count)
        vt=np.maximum(raw,0.)
        spot[j+1]=spot[j]*np.exp((r-q-.5*vt)*dt+np.sqrt(vt*dt)*z)
        if model=="Heston":
            zv=rho*z+np.sqrt(1-rho*rho)*rng.standard_normal(count)
            raw=raw+kappa*(theta-vt)*dt+xi*np.sqrt(vt*dt)*zv
        variance[j+1]=np.maximum(raw,0.)
    return spot,variance
