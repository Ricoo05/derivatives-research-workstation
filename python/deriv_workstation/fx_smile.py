"""FX volatility smile from at-the-money, 25-delta risk reversal and butterfly quotes.

Pillars: the delta-neutral straddle strike at the ATM volatility, and the
25-delta call and put strikes at sigma_ATM + BF +/- RR/2 (smile strangle
convention). A broker ("market") strangle quote is converted to the smile
strangle by requiring the smile to reprice the strangle struck at the
single-volatility 25-delta strikes. Between and beyond the pillars the smile
is the vanna-volga price of Castagna and Mercurio (2007): the Black-Scholes
price at the ATM volatility plus the cost of the pillar portfolio that hedges
the option's vega, vanna and volga. That reproduces all three pillars
exactly. Far wings can produce prices outside arbitrage bounds; those strikes
raise an error instead of returning a volatility.
"""
from dataclasses import dataclass
from math import exp, log, sqrt, pi

import numpy as np
from scipy.optimize import brentq

from .analytics import implied_vol
from .fx import atm_strike, fx_forward, garman_kohlhagen, strike_from_delta

STRANGLES = ("smile", "market")


def _greeks(spot, strike, t, rd, rf, vol):
    """Vega, vanna and volga under Garman-Kohlhagen (identical for calls and puts)."""
    w = vol*sqrt(t)
    d1 = (log(spot/strike) + (rd - rf)*t)/w + w/2
    d2 = d1 - w
    vega = spot*exp(-rf*t)*sqrt(t)*exp(-d1*d1/2)/sqrt(2*pi)
    return np.array([vega, -vega*d2/(spot*w), vega*d1*d2/vol])


@dataclass(frozen=True)
class FXSmile:
    spot: float
    years: float
    rate_domestic: float
    rate_foreign: float
    atm_vol: float
    risk_reversal: float
    butterfly: float
    convention: str = "spot"
    strangle: str = "smile"

    def __post_init__(self):
        if self.strangle not in STRANGLES:
            raise ValueError("Strangle convention must be 'smile' or 'market'")
        if min(self.spot, self.years, self.atm_vol) <= 0:
            raise ValueError("Spot, maturity and ATM volatility must be positive")
        smile_bf = self.butterfly if self.strangle == "smile" else self._smile_butterfly()
        object.__setattr__(self, "smile_butterfly", smile_bf)
        object.__setattr__(self, "pillars", self._pillars(smile_bf))

    @property
    def _args(self):
        return self.spot, self.years, self.rate_domestic, self.rate_foreign

    @property
    def premium_adjusted(self):
        return self.convention.startswith("premium_adjusted")

    def _pillars(self, bf):
        call_vol = self.atm_vol + bf + self.risk_reversal/2
        put_vol = self.atm_vol + bf - self.risk_reversal/2
        if min(call_vol, put_vol) <= 0:
            raise ValueError("Risk reversal and butterfly imply a nonpositive wing volatility")
        k_put = strike_from_delta(-.25, *self._args, put_vol, False, self.convention)
        k_atm = atm_strike(*self._args, self.atm_vol, premium_adjusted=self.premium_adjusted)
        k_call = strike_from_delta(.25, *self._args, call_vol, True, self.convention)
        if not k_put < k_atm < k_call:
            raise ValueError("Quotes give pillar strikes that are not increasing")
        return ((k_put, put_vol), (k_atm, self.atm_vol), (k_call, call_vol))

    def _vv_price(self, strike, call, pillars):
        atm = self.atm_vol
        flat = garman_kohlhagen(*self._args[:1], strike, *self._args[1:], atm, call)
        matrix = np.column_stack([_greeks(self.spot, k, self.years, self.rate_domestic, self.rate_foreign, atm)
                                  for k, _ in pillars])
        target = _greeks(self.spot, strike, self.years, self.rate_domestic, self.rate_foreign, atm)
        weights = np.linalg.solve(matrix, target)
        costs = [garman_kohlhagen(self.spot, k, self.years, self.rate_domestic, self.rate_foreign, v, True)
                 - garman_kohlhagen(self.spot, k, self.years, self.rate_domestic, self.rate_foreign, atm, True)
                 for k, v in pillars]
        return flat + float(weights @ costs)

    def price(self, strike, call=True):
        """Vanna-volga price in domestic currency per unit of foreign notional."""
        if strike <= 0:
            raise ValueError("Strike must be positive")
        return self._vv_price(strike, call, self.pillars)

    def vol(self, strike):
        """Black implied volatility of the vanna-volga price, from the out-of-the-money side."""
        forward = fx_forward(*self._args)
        call = strike >= forward
        try:
            return implied_vol(self.price(strike, call), self.spot, strike, self.years, self.rate_domestic,
                               self.rate_foreign, call)
        except ValueError as exc:
            raise ValueError(f"The vanna-volga price at strike {strike:g} has no implied volatility. "
                             "The strike lies too far in the wings for this smile.") from exc

    def first_order_vol(self, strike):
        """Castagna-Mercurio closed-form first-order approximation, for comparison."""
        (k1, v1), (k2, v2), (k3, v3) = self.pillars
        y1 = log(k2/strike)*log(k3/strike)/(log(k2/k1)*log(k3/k1))
        y2 = log(strike/k1)*log(k3/strike)/(log(k2/k1)*log(k3/k2))
        y3 = log(strike/k1)*log(strike/k2)/(log(k3/k1)*log(k3/k2))
        return y1*v1 + y2*v2 + y3*v3

    def _smile_butterfly(self):
        """Smile strangle that reprices the broker strangle quoted at one volatility."""
        single = self.atm_vol + self.butterfly
        k_call = strike_from_delta(.25, *self._args, single, True, self.convention)
        k_put = strike_from_delta(-.25, *self._args, single, False, self.convention)
        target = (garman_kohlhagen(self.spot, k_call, self.years, self.rate_domestic, self.rate_foreign, single, True)
                  + garman_kohlhagen(self.spot, k_put, self.years, self.rate_domestic, self.rate_foreign, single, False))

        def error(bf):
            pillars = self._pillars(bf)
            return self._vv_price(k_call, True, pillars) + self._vv_price(k_put, False, pillars) - target
        width = max(.05, 2*abs(self.butterfly))
        return brentq(error, self.butterfly - width, self.butterfly + width, xtol=1e-14)

    def strikes_and_vols(self):
        return [dict(label=label, strike=k, vol=v) for label, (k, v) in zip(("25d put", "ATM DNS", "25d call"),
                                                                           self.pillars)]


__all__ = ["FXSmile", "STRANGLES"]
