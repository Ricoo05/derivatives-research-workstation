"""Run from the repository root. Record all repetitions and machine information."""
import json,platform,sys,os
from pathlib import Path
from time import perf_counter
from statistics import median
import numpy as np
from finos_core import ENGINE,Contract,price,monte_carlo
from finos_core.heston import surface,calibrate
from finos_core.pde import european_pde
from finos_core.risk import book
from backend.workflows import snapshot
rows=[]
def measure(name,count,fn,workers=1):
    fn()
    samples=[]
    for _ in range(5):
        start=perf_counter()
        fn()
        samples.append((perf_counter()-start)*1000)
    rows.append(dict(workload=name,count=count,workers=workers,median_ms=median(samples),samples_ms=samples))

def main():
    c=Contract(100,100,1,.05,0,.2,True)
    for n in (10000,100000,1000000):
        for workers in ([1,4] if ENGINE=="C++20" else [1]):
            measure("Antithetic GBM",n,lambda:monte_carlo(c,n,42,True,workers),workers)
            estimate,se=monte_carlo(c,n,42,True,workers)
            rows[-1].update(value=estimate,standard_error=se,absolute_error=abs(estimate-price(c)),paths_per_second=1000*n/rows[-1]["median_ms"])
    for n in (100,1000,10000):
        positions=[dict(strike=85+i%31,years=.25+(i%8)/4,call=i%2==0,quantity=(-1)**(i//2)) for i in range(n)]
        measure("Portfolio marks and Greeks",n,lambda:book(100,.035,.012,.2,positions))
    for n in (80,160,320):
        args=(100,100,1,.05,0,.2)
        measure("Crank–Nicolson",n,lambda:european_pde(*args,n=n,steps=n))
        rows[-1]["absolute_error"]=abs(european_pde(*args,n=n,steps=n)-price(c))
    chain=snapshot()["chain"]
    grid=100,np.array(chain["strikes"]),chain["tenors"],.035,.012
    measure("Heston surface",78,lambda:surface(*grid,(2,.04,.35,-.65,.05)))
    measure("Heston calibration",78,lambda:calibrate(*grid,chain["prices"],(1.5,.06,.4,-.4,.035)))
    out=dict(engine=ENGINE,platform=platform.platform(),processor=platform.processor(),python=sys.version.split()[0],
             logical_cpus=os.cpu_count(),numpy=np.__version__,rows=rows)
    dest=Path("benchmarks/results.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out,indent=2),encoding="utf8")
    for row in rows: print(row["workload"],row["count"],round(row["median_ms"],3))
if __name__=="__main__": main()
