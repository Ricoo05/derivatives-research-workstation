"""Seeded random and edge-of-range requests: every response is a valid result or a clean 422, never a 500."""
import json
import random

import pytest
from fastapi.testclient import TestClient

from backend.app import app

ROUNDS = 25


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["DERIVWS_DB"] = str(tmp_path_factory.mktemp("fuzz") / "db.sqlite")
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def pick(rng, lo, hi, edges=True):
    """Uniform draw, with extra weight on the bounds and values just inside or outside them."""
    if edges and rng.random() < .35:
        return rng.choice([lo, hi, lo + (hi - lo)*1e-6, hi - (hi - lo)*1e-6, lo - (hi - lo)*1e-3, hi + (hi - lo)*1e-3])
    return rng.uniform(lo, hi)


def check(response):
    assert response.status_code in (200, 201, 202, 422), (response.status_code, response.text[:300])
    body = response.json()
    if response.status_code == 422:
        assert "detail" in body
        # Messages must explain the problem, not leak solver internals.
        assert not any(text in str(body["detail"]) for text in ("must have different signs", "is NaN", "Traceback"))
    else:
        json.dumps(body, allow_nan=False)


def run_pricing(rng):
    return "/api/run", dict(module="pricing", settings=dict(
        spot=pick(rng, 1, 10000), strike=pick(rng, 1, 10000), years=pick(rng, .02, 5), rate=pick(rng, -.1, .25),
        dividend=pick(rng, 0, .2), vol=pick(rng, .01, 1), call=rng.random() < .5, paths=2048,
        exercise_style=rng.choice(["european", "european", "american"]),
        **({"fft": dict(model=rng.choice(["BSM", "Heston", "Merton"]), points=rng.choice([4096, 8192, 16384]),
                        damping=pick(rng, .2, 4))} if rng.random() < .4 else {}),
        **({"mc_sensitivities": dict(method=rng.choice(["pathwise", "likelihood_ratio", "finite_difference"]),
                                     payoff=rng.choice(["vanilla", "digital"]), paths=rng.choice([1000, 20000]),
                                     bump=pick(rng, 1e-5, .2))} if rng.random() < .4 else {})))


def run_surface(rng):
    return "/api/run", dict(module="surface", settings=dict(
        spot=pick(rng, 1, 10000), rate=pick(rng, -.1, .25), dividend=pick(rng, 0, .2),
        kappa=pick(rng, .1, 8), theta=pick(rng, .005, .25), xi=pick(rng, .05, 1.5), rho=pick(rng, -.95, .95),
        v0=pick(rng, .005, .25)))


def rates_curve(rng):
    # Mostly plausible curves with occasional wild quotes, so both success and rejection are exercised.
    wild = rng.random() < .3
    level = rng.uniform(-.005, .08)
    quote = (lambda: pick(rng, -.05, .3)) if wild else (lambda: level + rng.uniform(-.004, .004))
    quotes = [dict(kind="deposit", maturity=round(pick(rng, .05, 1, False), 2), rate=quote())]
    for years in sorted(rng.sample(range(1, 31), rng.randint(1, 6))):
        quotes.append(dict(kind="swap", maturity=years, rate=quote(), frequency=rng.choice([1, 2, 4, 12])))
    body = dict(quotes=quotes)
    if rng.random() < .6:
        body["bond"] = dict(maturity=pick(rng, .1, 50), coupon=pick(rng, 0, .3), frequency=rng.choice([1, 2, 4, 12]))
    if rng.random() < .6:
        body["cap"] = dict(maturity=pick(rng, .1, 30), strike=pick(rng, -.05, .3), vol=pick(rng, .001, 5),
                           model=rng.choice(["black", "normal"]), frequency=rng.choice([1, 2, 4, 12]))
    if rng.random() < .6:
        body["swap"] = dict(maturity=pick(rng, .1, 50), fixed_rate=pick(rng, -.05, .3))
    return "/api/rates/curve", body


def fx_options(rng):
    return "/api/fx/options", dict(
        spot=pick(rng, .01, 1e5), years=pick(rng, .01, 30), rate_domestic=pick(rng, -.1, .5),
        rate_foreign=pick(rng, -.1, .5), vol=pick(rng, .001, 3), strike=pick(rng, .01, 1e5), call=rng.random() < .5,
        convention=rng.choice(["spot", "forward", "premium_adjusted_spot", "premium_adjusted_forward"]))


def fx_smile(rng):
    return "/api/fx/smile", dict(
        spot=pick(rng, .01, 1e5), years=pick(rng, .01, 30), rate_domestic=pick(rng, -.1, .5),
        rate_foreign=pick(rng, -.1, .5), atm_vol=pick(rng, .001, 3),
        **(dict(risk_reversal=pick(rng, -1, 1), butterfly=pick(rng, -.5, 1)) if rng.random() < .3 else
           dict(risk_reversal=rng.uniform(-.03, .03), butterfly=rng.uniform(0, .01))),
        convention=rng.choice(["spot", "forward", "premium_adjusted_spot",
                                                             "premium_adjusted_forward"]),
        strangle=rng.choice(["smile", "market"]), points=rng.choice([5, 41, 201]))


def credit_cds(rng):
    quotes = [dict(maturity=m, spread=pick(rng, 1e-5, .5)) for m in sorted(rng.sample(range(1, 31), rng.randint(1, 5)))]
    body = dict(rate=pick(rng, -.05, .3), quotes=quotes, recovery=pick(rng, 0, .99), frequency=rng.choice([1, 2, 4, 12]))
    if rng.random() < .5:
        n = rng.randint(2, 12)
        body["exposure"] = dict(times=sorted(rng.sample(range(0, 40), n)),
                                expected_exposure=[rng.uniform(0, 1e6) for _ in range(n)])
    return "/api/credit/cds", body


def schedule(rng):
    from datetime import date, timedelta
    start = date(1990, 1, 1) + timedelta(days=rng.randrange(40000))
    return "/api/rates/schedule", dict(
        effective=start.isoformat(), termination=(start + timedelta(days=rng.randrange(-5, 20000))).isoformat(),
        months=rng.choice([0, 1, 3, 6, 12, 121]), calendars=rng.sample(["weekends", "us_settlement", "target"],
                                                                          rng.randint(1, 3)),
        convention=rng.choice(["following", "modified_following", "preceding", "modified_preceding", "unadjusted"]),
        end_of_month=rng.random() < .5, day_count=rng.choice(["act360", "act365f", "thirty360", "thirty_e_360",
                                                               "act_act_isda"]))


def exposure(rng):
    product = rng.choice(["fx_forward", "payer_swap"])
    return "/api/credit/exposure", dict(
        product=product, maturity=rng.choice([1, 2, 5, 2.5, pick(rng, .05, 30)]), paths=1000, spreads=[
            dict(maturity=pick(rng, .5, 30), spread=pick(rng, 1e-5, .5))], rho=pick(rng, -1, 1),
        recovery=pick(rng, 0, .99), vol=pick(rng, .001, 3), steps_per_year=rng.choice([1, 4, 52]),
        curve=[dict(kind="deposit", maturity=.5, rate=.03), dict(kind="swap", maturity=2, rate=.035),
               dict(kind="swap", maturity=10, rate=.04)] if product == "payer_swap" else [])


GENERATORS = [run_pricing, run_surface, rates_curve, fx_options, fx_smile, credit_cds, schedule, exposure]


@pytest.mark.parametrize("generator", GENERATORS, ids=lambda g: g.__name__)
def test_random_requests_never_crash(client, generator):
    rng = random.Random(GENERATORS.index(generator) + 1000)
    statuses = []
    for _ in range(ROUNDS):
        path, body = generator(rng)
        response = client.post(path, json=body)
        check(response)
        statuses.append(response.status_code)
    # The generators must actually reach successful computations, not only validation errors.
    assert statuses.count(200) >= 3, [s for s in statuses]
