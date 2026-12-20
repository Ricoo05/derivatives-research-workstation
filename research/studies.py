"""Shared calculations for the notebooks and research report."""
import numpy as np
from deriv_workstation import Contract, price, monte_carlo
from deriv_workstation.pde import european_pde
from deriv_workstation.risk import mark, tail

SEED = 42
PARAMS = (2., .04, .35, -.65, .05)
BASE = (100., 100., 1., .05, 0., .2, True)

def mc_study(counts):
    contract = Contract(*BASE)
    rows = []
    # Independent replications for each path count, paired across methods by seed.
    for n in counts:
        for anti in (False, True):
            trials = np.asarray([monte_carlo(contract,n,SEED+j,anti,1) for j in range(24)])
            errors = trials[:,0] - price(contract)
            rows.append(dict(paths=n,antithetic=anti,rmse=float(np.sqrt(np.mean(errors**2))),
                             mean_se=float(trials[:,1].mean())))
    return rows

def pde_study(sizes):
    exact = price(Contract(*BASE))
    return [(n, abs(european_pde(*BASE,n=n,steps=n)-exact)) for n in sizes]

def rolling_backtest():
    """Rolling historical simulation applied to a synthetic, constant-maturity book."""
    rng = np.random.default_rng(SEED)
    returns = rng.standard_normal(1000)*.24/np.sqrt(252)
    spots = 100*np.exp(np.r_[0.,np.cumsum(returns)])
    window,confidence = 250,.975
    rows = []
    def value(s,t):
        return 10*mark(s,100,t,.035,.012,.2,True)-6*mark(s,95,t,.035,.012,.2,False)
    for i in range(window,len(returns)):
        current = value(spots[i],1)
        stressed = value(spots[i]*np.exp(returns[i-window:i]),1-1/252)
        var,es = tail(current-stressed,confidence)
        loss = current-value(spots[i+1],1-1/252)
        rows.append((loss,var,es))
    values = np.asarray(rows)
    hits = int((values[:,0]>values[:,1]).sum())
    return values,hits,float(len(values)*(1-confidence))

def figures(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    dest = Path(output)
    dest.mkdir(parents=True,exist_ok=True)
    mc = mc_study([1024,4096,16384,65536])
    pde = pde_study([40,80,160,320,640])
    fig,axes = plt.subplots(1,2,figsize=(9.4,3.25),layout="constrained")
    for anti,label in [(False,"Plain"),(True,"Antithetic")]:
        rows = [row for row in mc if row["antithetic"]==anti]
        axes[0].loglog([row["paths"] for row in rows],[row["rmse"] for row in rows],"o-",label=label)
    axes[0].set(title="Monte Carlo convergence",xlabel="Terminal paths",ylabel="Empirical RMSE (USD)")
    axes[0].legend(frameon=False)
    axes[1].loglog(*zip(*pde),"o-",color="#257985")
    axes[1].set(title="Crank–Nicolson refinement",xlabel="Spatial intervals",ylabel="Absolute error (USD)")
    for ax, ticks in zip(axes, [[1024,4096,16384,65536],[40,80,160,320,640]], strict=True):
        ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
    for ax in axes:
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.grid(alpha=.2)
    fig.savefig(dest/"convergence.png",dpi=200)
    plt.close(fig)
    v,hits,expected = rolling_backtest()
    fig,ax = plt.subplots(figsize=(9.4,2.65),layout="constrained")
    ax.plot(v[:,0],lw=.55,color="#73839e",label="Realized synthetic loss")
    ax.plot(v[:,1],lw=1.1,color="#257985",label="97.5% VaR")
    mask = v[:,0]>v[:,1]
    ax.scatter(np.where(mask)[0],v[mask,0],s=9,color="#ad513a",label="Exception",zorder=4)
    ax.set(xlabel="Out-of-sample day",ylabel="Portfolio loss (USD)",title="Rolling VaR on a synthetic book")
    ax.legend(frameon=False,ncol=3)
    ax.grid(alpha=.2)
    fig.savefig(dest/"risk-backtest.png",dpi=200)
    plt.close(fig)
    return dict(mc=mc,pde=pde,observations=len(v),exceptions=hits,expected=expected)


def extension_figures(output):
    """Monte Carlo Greek error scaling, and the rates, FX and credit curves used in the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    from deriv_workstation.credit import bootstrap_hazards
    from deriv_workstation.fx import CONVENTIONS, delta
    from deriv_workstation.rates import Deposit, Swap, bootstrap, flat_curve
    from deriv_workstation.sensitivities import mc_sensitivities
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    counts = [10_000, 40_000, 160_000, 640_000]
    errors = {method: [mc_sensitivities(100, 105, .8, .03, .01, .22, method=method, paths=n, seed=SEED)
                       ["delta"]["standard_error"] for n in counts]
              for method in ("pathwise", "likelihood_ratio")}
    fig, ax = plt.subplots(figsize=(9.4, 2.9), layout="constrained")
    for method, label in (("pathwise", "Pathwise"), ("likelihood_ratio", "Likelihood ratio")):
        ax.loglog(counts, errors[method], "o-", label=label)
    ax.set(title="Monte Carlo delta standard error", xlabel="Paths", ylabel="Standard error")
    ax.set_xticks(counts, [f"{n:,}" for n in counts])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(dest/"mc-greeks.png", dpi=200)
    plt.close(fig)

    quotes = [Deposit(.25, .031), Deposit(.5, .033), Swap(1, .035), Swap(2, .037, 2), Swap(3, .038, 2),
              Swap(5, .039), Swap(7, .0395), Swap(10, .04)]
    curve = bootstrap(quotes)
    grid = np.linspace(.05, 10, 200)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), layout="constrained")
    axes[0].plot(grid, [100*curve.zero(t) for t in grid], label="Zero (continuous)")
    axes[0].plot(grid[:-1], [100*curve.forward(a, a + .25) for a in grid[:-1]], label="3m forward")
    axes[0].set(title="Bootstrapped curve", xlabel="Years", ylabel="Rate (%)")
    axes[0].legend(frameon=False, fontsize=7)
    strikes = np.linspace(1.0, 1.25, 120)
    for convention in CONVENTIONS:
        axes[1].plot(strikes, [delta(1.085, k, .75, .042, .028, .095, True, convention) for k in strikes],
                     label=convention.replace("premium_adjusted", "PA").replace("_", " "))
    axes[1].set(title="FX call delta conventions", xlabel="Strike", ylabel="Delta")
    axes[1].legend(frameon=False, fontsize=7)
    credit = bootstrap_hazards(flat_curve(.035), [(1, .006), (3, .009), (5, .012), (7, .0135), (10, .015)])
    axes[2].plot(grid, credit.survival(grid), color="#257985")
    axes[2].set(title="CDS-implied survival", xlabel="Years", ylabel="Survival probability")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(dest/"extensions.png", dpi=200)
    plt.close(fig)
    return dict(mc_delta_standard_errors=errors, counts=counts)


if __name__ == "__main__":
    import json
    from pathlib import Path
    report = Path(__file__).resolve().parent / "reports"
    print(json.dumps(figures(report/"figures"),indent=2))
    print(json.dumps(extension_figures(report/"figures"),indent=2))
