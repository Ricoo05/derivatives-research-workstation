"""Calendars, business-day adjustment, day counts and schedules, checked against QuantLib."""
import os
import random
from datetime import date, timedelta

import pytest

try:
    import QuantLib as ql
except ImportError:
    if os.environ.get("DERIVWS_REQUIRE_QUANTLIB") == "1":
        raise
    ql = None

from deriv_workstation.conventions import Calendar, add_months, easter_sunday, schedule, year_fraction

needs_ql = pytest.mark.skipif(ql is None, reason="QuantLib not installed")


def test_known_holidays_and_easter():
    assert [easter_sunday(y) for y in (2024, 2025, 2026)] == [date(2024, 3, 31), date(2025, 4, 20), date(2026, 4, 5)]
    us, target = Calendar("us_settlement"), Calendar("target")
    assert not us.is_business_day(date(2026, 7, 3))       # 4 July falls on a Saturday
    assert not us.is_business_day(date(2026, 6, 19))      # Juneteenth
    assert us.is_business_day(date(2021, 6, 18))          # before Juneteenth applied
    assert not us.is_business_day(date(2021, 12, 31))     # Saturday New Year observed on Friday
    assert not target.is_business_day(date(2026, 4, 3))   # Good Friday
    assert target.is_business_day(date(2026, 7, 3))
    joint = Calendar("us_settlement", "target")
    assert not joint.is_business_day(date(2026, 4, 3)) and not joint.is_business_day(date(2026, 6, 19))


def test_adjustment_rules():
    c = Calendar("target")
    saturday = date(2026, 1, 31)
    assert c.adjust(saturday, "following") == date(2026, 2, 2)
    assert c.adjust(saturday, "modified_following") == date(2026, 1, 30)
    assert c.adjust(date(2026, 5, 2), "modified_preceding") == date(2026, 5, 4)  # 1 May is a holiday
    assert c.advance(date(2026, 4, 2), 1) == date(2026, 4, 7)   # over Good Friday and Easter Monday
    assert c.is_end_of_month(date(2026, 1, 30)) and c.end_of_month(date(2026, 1, 5)) == date(2026, 1, 30)
    with pytest.raises(ValueError):
        c.adjust(saturday, "nearest")
    with pytest.raises(ValueError):
        Calendar("mars")
    with pytest.raises(ValueError):
        c.is_business_day(date(2150, 1, 1))


def test_day_counts_known_values():
    a, b = date(2024, 2, 28), date(2024, 8, 31)
    assert year_fraction(a, b, "act360") == 185/360
    assert year_fraction(a, b, "act365f") == 185/365
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), "thirty360") == 60/360
    assert year_fraction(date(2023, 7, 1), date(2024, 7, 1), "act_act_isda") == pytest.approx(184/365 + 182/366)
    assert year_fraction(b, a, "act360") == -185/360
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 4, 30), 1, end_of_month=True) == date(2024, 5, 31)


def test_schedule_short_front_stub():
    dates = schedule(date(2026, 1, 15), date(2028, 6, 30), 6, Calendar("us_settlement"))
    assert dates[0] == date(2026, 1, 15) and dates[1] == date(2026, 6, 30)
    assert dates[-1] == date(2028, 6, 30) and len(dates) == 6
    with pytest.raises(ValueError):
        schedule(date(2026, 1, 1), date(2025, 1, 1), 6)


def qd(d):
    return ql.Date(d.day, d.month, d.year)


@needs_ql
@pytest.mark.parametrize("name", ["us_settlement", "target", "weekends"])
def test_calendars_match_quantlib_1990_2099(name):
    reference = {"us_settlement": ql.UnitedStates(ql.UnitedStates.Settlement), "target": ql.TARGET(),
                 "weekends": ql.WeekendsOnly()}[name]
    calendar, day = Calendar(name), date(1990, 1, 1)
    while day <= date(2099, 12, 31):
        assert calendar.is_business_day(day) == reference.isBusinessDay(qd(day)), day
        day += timedelta(days=1)


@needs_ql
def test_day_counts_and_adjustment_match_quantlib():
    counts = {"act360": ql.Actual360(), "act365f": ql.Actual365Fixed(),
              "thirty360": ql.Thirty360(ql.Thirty360.BondBasis), "thirty_e_360": ql.Thirty360(ql.Thirty360.European),
              "act_act_isda": ql.ActualActual(ql.ActualActual.ISDA)}
    rules = {"following": ql.Following, "modified_following": ql.ModifiedFollowing, "preceding": ql.Preceding,
             "modified_preceding": ql.ModifiedPreceding}
    joint = Calendar("us_settlement", "target")
    reference = ql.JointCalendar(ql.UnitedStates(ql.UnitedStates.Settlement), ql.TARGET())
    rng = random.Random(7)
    for _ in range(5000):
        a = date(1995, 1, 1) + timedelta(days=rng.randrange(30000))
        b = a + timedelta(days=rng.randrange(1, 12000))
        if b.year > 2099:
            continue
        for name, count in counts.items():
            assert year_fraction(a, b, name) == pytest.approx(count.yearFraction(qd(a), qd(b)), abs=1e-15)
        for name, rule in rules.items():
            assert qd(joint.adjust(a, name)) == reference.adjust(qd(a), rule)


@needs_ql
@pytest.mark.parametrize("convention,rule", [("modified_following", "ModifiedFollowing"), ("following", "Following"),
                                             ("preceding", "Preceding"), ("modified_preceding", "ModifiedPreceding"),
                                             ("unadjusted", "Unadjusted")])
def test_backward_schedules_match_quantlib(convention, rule):
    rng = random.Random(11)
    for name, reference in (("target", ql.TARGET()), ("us_settlement", ql.UnitedStates(ql.UnitedStates.Settlement))):
        for _ in range(1500):
            effective = date(2000, 1, 1) + timedelta(days=rng.randrange(20000))
            months, eom = rng.choice([1, 3, 6, 12]), rng.random() < .6
            termination = add_months(effective, rng.randrange(1, 120)) + timedelta(days=rng.randrange(40))
            if termination.year > 2099:
                continue
            ours = schedule(effective, termination, months, Calendar(name), convention, end_of_month=eom)
            theirs = ql.Schedule(qd(effective), qd(termination), ql.Period(months, ql.Months), reference,
                                 getattr(ql, rule), getattr(ql, rule), ql.DateGeneration.Backward, eom)
            assert [qd(d) for d in ours] == list(theirs), (name, effective, termination, months, eom)
