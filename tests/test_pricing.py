from math import exp,sqrt
import os
import numpy as np
import pytest
try:
    import QuantLib as ql
except ImportError:
    if os.environ.get("DERIVWS_REQUIRE_QUANTLIB") == "1":
        raise
    ql = None
from deriv_workstation import Contract,price,monte_carlo,digital
from deriv_workstation.analytics import implied_vol,greeks
from deriv_workstation.heston import heston_calls,calibrate,surface
from deriv_workstation.pde import european_pde
from deriv_workstation.processes import paths

@pytest.mark.parametrize("k",[65,100,145])
@pytest.mark.parametrize("t",[.05,1,3])
@pytest.mark.parametrize("call",[True,False])
def test_black(k,t,call):
    if ql is None: pytest.skip("QuantLib binary unavailable")
    typ=ql.Option.Call if call else ql.Option.Put
    reference=ql.blackFormula(typ,k,100*exp(.02*t),.23*sqrt(t),exp(-.03*t))
    result=price(Contract(100,k,t,.03,.01,.23,call))
    assert result==pytest.approx(reference,abs=3e-13)
    assert result>=0

@pytest.mark.parametrize("method",["brent","newton","bisection"])
def test_iv(method):
    value=price(Contract(100,105,1,.03,.01,.31,False))
    assert implied_vol(value,100,105,1,.03,.01,False,method)==pytest.approx(.31,abs=1e-11)
    with pytest.raises(ValueError): implied_vol(101,100,105,1,.03,.01)

def test_mc_and_greeks():
    s,k,t,r,q,v=100,104,1,.04,.01,.22
    c=Contract(s,k,t,r,q,v,True)
    x,se=monte_carlo(c,100000,73,True,4)
    assert abs(x-price(c))<5*se
    assert (x,se)==monte_carlo(c,100000,73,True,1)
    g=greeks(s,k,t,r,q,v)
    def f(s=s,t=t,r=r,v=v,k=k): return price(Contract(s,k,t,r,q,v,True))
    h=.001
    for name,variable in [("vega","v"),("rho","r"),("delta","s"),("theta","t")]:
        val=locals()[variable]
        bump=1e-5
        approx=(f(**{variable:val+bump})-f(**{variable:val-bump}))/(2*bump)
        assert g[name]==pytest.approx((-1 if name=="theta" else 1)*approx,rel=1e-7)
    assert g["gamma"]==pytest.approx((f(s=s+h)-2*f()+f(s=s-h))/h**2,rel=2e-6)
    assert digital(c)==pytest.approx((f(k=k-h)-f(k=k+h))/(2*h),rel=1e-8)

def test_pde_convergence():
    args=(100,100,1,.05,.01,.2)
    ref=price(Contract(*args,True))
    errors=[abs(european_pde(*args,n=n,steps=n)-ref) for n in (80,160,320)]
    assert errors[0]>3*errors[1]>9*errors[2] and errors[-1]<.004
    with pytest.raises(ValueError,match="stability"): european_pde(*args,method="explicit",steps=10)

PARAMS=(2,.04,.35,-.65,.05)
@pytest.mark.parametrize("days",[90,365,730])
def test_heston_reference(days):
    if ql is None: pytest.skip("QuantLib binary unavailable")
    today=ql.Date(2,1,2024)
    ql.Settings.instance().evaluationDate=today
    def curve(rate): return ql.YieldTermStructureHandle(ql.FlatForward(today,rate,ql.Actual365Fixed()))
    kappa,theta,xi,rho,v0=PARAMS
    proc=ql.HestonProcess(curve(.035),curve(.012),ql.QuoteHandle(ql.SimpleQuote(100)),v0,kappa,theta,xi,rho)
    engine=ql.AnalyticHestonEngine(ql.HestonModel(proc))
    for k,value in zip([80,95,110,125],heston_calls(100,[80,95,110,125],days/365,.035,.012,PARAMS)):
        opt=ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call,k),ql.EuropeanExercise(today+days))
        opt.setPricingEngine(engine)
        assert value==pytest.approx(opt.NPV(),abs=3e-7)

def test_calibration():
    strikes=np.array([85.,95.,100.,105.,115.])
    tenors=[.25,.5,1,2]
    data=surface(100,strikes,tenors,.03,.01,PARAMS)
    assert sum(data["violations"].values())==0
    fit=calibrate(100,strikes,tenors,.03,.01,data["prices"],[1.5,.06,.4,-.4,.035])
    assert fit["success"] and fit["rmse"]<1e-6
    assert np.allclose(fit["parameters"],PARAMS,atol=1e-5)

@pytest.mark.parametrize("model",["Heston","GBM"])
def test_martingale(model):
    spot,var=paths(100,.5,.04,.01,.2,80,12000,43,model,PARAMS)
    expected=100*exp(.03*.5)
    assert abs(spot[-1].mean()-expected)<5*spot[-1].std()/sqrt(12000)
    assert np.all(var>=0)

def test_limits():
    assert price(Contract(100,98,0,.03,.01,.2,True))==2
    assert price(Contract(100,100,1,.03,.01,0,True))==pytest.approx(100*(exp(-.01)-exp(-.03)))
    with pytest.raises(ValueError): price(Contract(-1,2,1,0,0,.2,True))
