import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm
from deriv_workstation import price,Contract
from deriv_workstation.heston import heston_calls
from deriv_workstation.risk import tail,risk,hedge,var_backtest
from backend.schemas import Settings

@pytest.mark.parametrize("call",[True,False])
@pytest.mark.parametrize("k",[80,100,115])
def test_independent_discounted_payoff_integration(k,call):
    def integrand(z):
        terminal=100*np.exp(.03-.5*.23**2+.23*z)
        return np.exp(-.04)*max((1 if call else -1)*(terminal-k),0)*norm.pdf(z)
    boundary=(np.log(k/100)-.03+.5*.23**2)/.23
    oracle=quad(integrand,-12,12,points=[boundary],epsabs=1e-12)[0]
    assert price(Contract(100,k,1,.04,.01,.23,call))==pytest.approx(oracle,abs=2e-12)

def test_published_heston():
    # QuantLib testAnalyticVsCached, Actual/Actual ISDA from 27 Dec 2004 to 28 Mar 2005.
    value=heston_calls(1,[1.05],5/366+86/365,.0225,.02,[3.16,.09,.4,-.2,.1])[0]
    assert abs(value-.0404774515)<1e-8

def test_fractional_tail():
    assert tail([0,1,2,5],.625)==pytest.approx((2,4))
    assert tail([-1,0,2,5],.75)==pytest.approx((2,5))

def test_var_correct_coverage_can_hide_clustered_exceptions():
    hits = np.repeat([0, 1], [95, 5])
    result = var_backtest(hits, np.zeros(100), .95)
    assert result["exception_indices"] == [95, 96, 97, 98, 99]
    assert result["transitions"] == [[94, 1], [0, 4]]
    assert result["unconditional_coverage"]["p_value"] == pytest.approx(1)
    assert result["independence"]["p_value"] < .001
    assert result["conditional_coverage"]["p_value"] < .001

def test_var_no_exceptions_leaves_independence_unidentified():
    result = var_backtest(np.zeros(100), np.zeros(100), .95)
    assert result["exceptions"] == 0
    assert result["unconditional_coverage"]["statistic"] == pytest.approx(-200*np.log(.95))
    assert result["independence"] is None
    assert result["conditional_coverage"] is None
    with pytest.raises(ValueError):
        var_backtest([0, 1, 2], [1, 1, np.nan], .95)

def test_risk_offset():
    p=dict(strike=100,years=1,call=True,quantity=10)
    rows=[p,{**p,"quantity":-10}]
    out=risk(100,.03,.01,.2,rows,np.array([-.1,.02,.08]),1,.95,-.15,.1)
    assert out["var"]==out["es"]==out["scenario_pnl"]==out["npv"]==0

def test_hedge_account():
    args=(100,100,1,.03,0,.2,.2,64,2000,42)
    free,paid=hedge(*args,0),hedge(*args,5)
    assert paid["mean"]<free["mean"] and free["mean_cost"]==0
    for _,s,liability,stock,cash,fees,net in paid["trace"]:
        assert net==pytest.approx(stock*s+cash-liability)
    assert paid["trace"][-1][3]==0

def test_experiment(tmp_path,monkeypatch):
    from backend.app import run,save,restore
    from backend.schemas import Run
    monkeypatch.setenv("DERIVWS_DB",str(tmp_path/"exp.db"))
    spec=Run(module="pricing",settings=Settings())
    record=restore(save(spec)["id"])
    assert record["result"]==run(Run(**record["spec"]))["result"]
