"""Business-day calendars, adjustment rules, day counts and dated schedules.

Holiday rules follow the published definitions of the US settlement calendar
and the TARGET2 calendar as implemented by QuantLib, which the tests use as the
reference. Rules cover 1990 to 2099. Earlier and later years raise an error,
because historical holiday changes outside that range are not modelled.
"""
from calendar import monthrange
from datetime import date, timedelta
from functools import lru_cache

FIRST_YEAR, LAST_YEAR = 1990, 2099
CONVENTIONS = ("following", "modified_following", "preceding", "modified_preceding", "unadjusted")
DAY_COUNTS = ("act360", "act365f", "thirty360", "thirty_e_360", "act_act_isda")


def _check_year(year):
    if not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f"Calendar rules cover {FIRST_YEAR} to {LAST_YEAR}")


@lru_cache(maxsize=None)
def easter_sunday(year):
    """Gregorian Easter by the anonymous algorithm (Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    f = (b + 8)//25
    g = (b - f + 1)//3
    h = (19*a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2*e + 2*i - h - k) % 7
    m = (a + 11*h + 22*l)//451
    month, day = divmod(h + l - 7*m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year, month, weekday, n):
    """n-th weekday (Monday=0) of a month; n=-1 is the last."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7*(n - 1))
    last = date(year, month, monthrange(year, month)[1])
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day):
    """Saturday holidays move to Friday and Sunday holidays to Monday."""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


@lru_cache(maxsize=None)
def _us_settlement(year):
    _check_year(year)
    days = {
        _nth_weekday(year, 1, 0, 3) if year >= 1983 else None,  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),   # Washington's Birthday
        _nth_weekday(year, 5, 0, -1),  # Memorial Day
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),   # Labor Day
        _nth_weekday(year, 10, 0, 2),  # Columbus Day
        _observed(date(year, 11, 11)),  # Veterans Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),
    }
    new_year = date(year, 1, 1)
    days.add(new_year + timedelta(days=1) if new_year.weekday() == 6 else new_year)
    # A Saturday New Year's Day is observed on the preceding Friday, 31 December.
    if date(year + 1, 1, 1).weekday() == 5:
        days.add(date(year, 12, 31))
    if year >= 2022:
        days.add(_observed(date(year, 6, 19)))  # Juneteenth
    days.discard(None)
    return frozenset(days)


@lru_cache(maxsize=None)
def _target(year):
    _check_year(year)
    days = {date(year, 1, 1), date(year, 12, 25)}
    if year >= 2000:
        easter = easter_sunday(year)
        days |= {easter - timedelta(days=2), easter + timedelta(days=1), date(year, 5, 1), date(year, 12, 26)}
    if year in (1998, 1999, 2001):
        days.add(date(year, 12, 31))
    return frozenset(days)


HOLIDAYS = {"weekends": lambda year: frozenset(), "us_settlement": _us_settlement, "target": _target}


class Calendar:
    """A business-day calendar, or the joint calendar of several (a holiday in any is a holiday)."""

    def __init__(self, *names):
        names = names or ("weekends",)
        unknown = [n for n in names if n not in HOLIDAYS]
        if unknown:
            raise ValueError(f"Unknown calendar {unknown[0]}. Use one of {', '.join(HOLIDAYS)}")
        self.names = tuple(names)

    def is_holiday(self, day):
        return any(day in HOLIDAYS[name](day.year) for name in self.names)

    def is_business_day(self, day):
        return day.weekday() < 5 and not self.is_holiday(day)

    def adjust(self, day, convention="following"):
        if convention not in CONVENTIONS:
            raise ValueError(f"Unknown business-day convention. Use one of {', '.join(CONVENTIONS)}")
        if convention == "unadjusted" or self.is_business_day(day):
            return day
        step = 1 if convention in ("following", "modified_following") else -1
        moved = day
        while not self.is_business_day(moved):
            moved += timedelta(days=step)
        if convention.startswith("modified") and moved.month != day.month:
            return self.adjust(day, "preceding" if step == 1 else "following")
        return moved

    def advance(self, day, business_days):
        step = 1 if business_days >= 0 else -1
        remaining = abs(business_days)
        while remaining:
            day += timedelta(days=step)
            if self.is_business_day(day):
                remaining -= 1
        return day

    def is_end_of_month(self, day):
        """True on the last business day of a month, or a later non-business day in it."""
        return self.adjust(day + timedelta(days=1), "following").month != day.month

    def end_of_month(self, day):
        """Last business day of the month containing day."""
        return self.adjust(date(day.year, day.month, monthrange(day.year, day.month)[1]), "preceding")

    def business_days_between(self, start, end):
        """Business days in (start, end]."""
        count, day = 0, start
        while day < end:
            day += timedelta(days=1)
            count += self.is_business_day(day)
        return count


def add_months(day, months, end_of_month=False):
    """Calendar month arithmetic. With end_of_month, a month-end date maps to the target month-end."""
    total = day.year*12 + day.month - 1 + months
    year, month = divmod(total, 12)
    last = monthrange(year, month + 1)[1]
    if end_of_month and day.day == monthrange(day.year, day.month)[1]:
        return date(year, month + 1, last)
    return date(year, month + 1, min(day.day, last))


def year_fraction(start, end, basis):
    """Accrual fraction between two dates under a day-count convention."""
    if basis not in DAY_COUNTS:
        raise ValueError(f"Unknown day count. Use one of {', '.join(DAY_COUNTS)}")
    if end < start:
        return -year_fraction(end, start, basis)
    days = (end - start).days
    if basis == "act360":
        return days/360
    if basis == "act365f":
        return days/365
    d1, d2 = start.day, end.day
    if basis == "thirty360":
        # 30/360 bond basis (ISDA 2006 4.16(f)).
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif basis == "thirty_e_360":
        d1, d2 = min(d1, 30), min(d2, 30)
    else:  # act_act_isda
        if start.year == end.year:
            return days/(366 if monthrange(start.year, 2)[1] == 29 else 365)
        first = (date(start.year + 1, 1, 1) - start).days/(366 if monthrange(start.year, 2)[1] == 29 else 365)
        last = (end - date(end.year, 1, 1)).days/(366 if monthrange(end.year, 2)[1] == 29 else 365)
        return first + (end.year - start.year - 1) + last
    return (360*(end.year - start.year) + 30*(end.month - start.month) + (d2 - d1))/360


def schedule(effective, termination, months, calendar=None, convention="modified_following",
             termination_convention=None, end_of_month=False):
    """Backward-generated schedule of adjusted dates from effective to termination.

    Unadjusted dates step back from termination by whole periods; a short front
    stub absorbs the remainder. Returns the adjusted date list, first and last
    included, with duplicates from adjustment removed.
    """
    if termination <= effective:
        raise ValueError("Termination must follow the effective date")
    if months <= 0:
        raise ValueError("Period length in months must be positive")
    calendar = calendar or Calendar()
    unadjusted = [termination]
    k = 1
    while True:
        candidate = add_months(termination, -months*k, end_of_month)
        if candidate < effective:
            # The effective date starts the schedule unless it adjusts onto the earliest generated date.
            if calendar.adjust(unadjusted[-1], convention) != calendar.adjust(effective, convention):
                unadjusted.append(effective)
            break
        if calendar.adjust(unadjusted[-1], convention) != calendar.adjust(candidate, convention):
            unadjusted.append(candidate)
        k += 1
    unadjusted.reverse()
    last_rule = termination_convention or convention
    if end_of_month and calendar.is_end_of_month(termination):
        # Month-end rolling, matching QuantLib's backward rule: modified conventions roll to
        # the calendar's last business day; other conventions adjust the calendar month end.
        def month_end(d):
            return date(d.year, d.month, monthrange(d.year, d.month)[1])
        if convention.startswith("modified"):
            middle = [calendar.end_of_month(d) for d in unadjusted[1:-1]]
        else:
            middle = [calendar.adjust(month_end(d), convention) for d in unadjusted[1:-1]]
        if last_rule.startswith("modified"):
            last = calendar.end_of_month(termination)
        else:
            last = calendar.adjust(termination, last_rule)
        adjusted = [calendar.adjust(unadjusted[0], convention)] + middle + [last]
    else:
        adjusted = ([calendar.adjust(d, convention) for d in unadjusted[:-1]]
                    + [calendar.adjust(unadjusted[-1], last_rule)])
    result = []
    for d in adjusted:
        if not result or d > result[-1]:
            result.append(d)
    return result
