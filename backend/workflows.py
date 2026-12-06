from dataclasses import asdict
from functools import lru_cache

import numpy as np
from finos_core import Contract,price,monte_carlo
from finos_core.analytics import greeks
from finos_core.heston import surface,calibrate
from finos_core.lsm import longstaff_schwartz
from finos_core.processes import paths
from finos_core.pde import american_pde,european_pde
from finos_core.risk import risk,hedge
from .schemas import Settings,HestonParameters

def grid(s):
    return s*np.linspace(.82,1.18,13),[.25,.5,.75,1.,1.5,2.]

@lru_cache
def snapshot():
    c=Settings(calibration_initial=HestonParameters(kappa=1.5,theta=.06,xi=.4,rho=-.4,v0=.035))
    strikes,tenors=grid(c.spot)
    observations=surface(c.spot,strikes,tenors,c.rate,c.dividend,c.heston)
    return dict(id=c.snapshot,provenance="Synthetic simulation data",currency="USD",
                settings=c.model_dump(),chain=observations)

def pricing(c):
    args=c.spot,c.strike,c.years,c.rate,c.dividend,c.vol,c.call
    contract=Contract(*args)
    exact=price(contract)
    runs=[]
    for n in sorted({1024, max(1024,c.paths//16//2*2), max(1024,c.paths//4//2*2),c.paths}):
        value,se=monte_carlo(contract,n,c.seed,True,4)
        runs.append(dict(paths=n,value=value,se=se,low=value-1.96*se,high=value+1.96*se))
    x=np.linspace(c.spot*.65,c.spot*1.35,71)
    curve=[price(Contract(s,*args[1:])) for s in x]
    return dict(analytical=exact,pde=european_pde(*args),mc=runs[-1],convergence=runs,greeks=greeks(*args),
                spots=x.tolist(),curve=curve,payoff=np.maximum((1 if c.call else -1)*(x-c.strike),0).tolist())

def american_pricing(c):
    args = c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, c.call
    grids = [
        dict(spatial_intervals=size, time_steps=size, value=american_pde(*args, n=size, steps=size))
        for size in (400, 800)
    ]
    result = dict(
        exercise_style="american",
        method="backward_euler_policy_iteration",
        value=grids[-1]["value"],
        european_reference=price(Contract(*args)),
        intrinsic=max(0.0, (1 if c.call else -1) * (c.spot - c.strike)),
        grid_refinement=grids,
    )
    if c.american_mc is not None:
        result["lsm"] = asdict(longstaff_schwartz(*args, seed=c.seed, **c.american_mc.model_dump()))
    return result

def execute(module,c):
    if module=="pricing":
        return american_pricing(c) if c.exercise_style=="american" else pricing(c)
    strikes,tenors=grid(c.spot)
    if module=="surface": return surface(c.spot,strikes,tenors,c.rate,c.dividend,c.heston)
    if module=="calibration":
        data=snapshot()
        base=data["settings"]
        chain=data["chain"]
        initial=(c.calibration_initial or c).heston
        return calibrate(base["spot"],chain["strikes"],chain["tenors"],base["rate"],base["dividend"],chain["prices"],initial)
    if module in ("risk","scenario"):
        rng=np.random.default_rng(c.seed)
        # Physical log-return scenarios: zero mean log return, constant annual physical volatility.
        shocks=rng.normal(0,c.physical_vol*np.sqrt(c.days/252),4096)
        return risk(c.spot,c.rate,c.dividend,c.vol,[p.model_dump() for p in c.positions],shocks,
                    c.days,c.confidence,c.shock,c.vol_shock)
    if module=="hedging":
        return hedge(c.spot,c.strike,c.years,c.rate,c.dividend,c.vol,c.physical_vol,c.steps,1024,c.seed,c.costs,c.call)
    if module!="workbench": raise ValueError("Unknown research module")
    scheme = c.heston_scheme if c.model == "Heston" else "exact"
    spot,var=paths(c.spot,c.years,c.rate,c.dividend,c.vol,c.steps,1024,c.seed,c.model,c.heston,scheme=scheme)
    return dict(simulation_scheme=scheme,times=np.linspace(0,c.years,c.steps+1).tolist(),paths=spot[:,:12].T.tolist(),
                variance=var[:,:12].T.tolist(),terminal=spot[-1].tolist(),mean=spot.mean(axis=1).tolist(),
                quantiles=np.quantile(spot,[.05,.95],axis=1).tolist(),surface=surface(c.spot,strikes,tenors,c.rate,c.dividend,c.heston),
                pricing=pricing(c))
