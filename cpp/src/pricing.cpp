#include "derivws/pricing.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace derivws {
void Contract::validate() const {
    for (double x : {spot, strike, years, rate, dividend, vol})
        if (!std::isfinite(x)) throw std::invalid_argument("Inputs must be finite");
    if (spot <= 0 || strike <= 0 || years < 0 || vol < 0)
        throw std::invalid_argument("Positive spot and strike, nonnegative maturity and volatility required");
}
static double cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
static double log_ratio(double a, double b) {
    const double ratio = a / b;
    return ratio > 0 && std::isfinite(ratio) ? std::log(ratio) : std::log(a)-std::log(b);
}
double price(const Contract& c) {
    c.validate();
    const double a = c.spot * std::exp(-c.dividend*c.years), b = c.strike * std::exp(-c.rate*c.years);
    if (!std::isfinite(a) || !std::isfinite(b) || a == 0 || b == 0)
        throw std::range_error("Discounted inputs outside representable range");
    const double w = c.vol * std::sqrt(c.years), intrinsic = c.call ? a-b : b-a;
    if (w == 0) return std::max(0., intrinsic);
    if (a == b) return a * std::erf(w / std::sqrt(8.0));
    const double d1 = log_ratio(a,b)/w + w/2;
    const double d2 = d1-w;
    // Evaluate the out-of-the-money leg directly, then recover intrinsic by parity.
    const double time_value = a <= b ? a*cdf(d1)-b*cdf(d2) : b*cdf(-d2)-a*cdf(-d1);
    return std::max(0., intrinsic) + std::max(0.,time_value);
}
double digital(const Contract& c) {
    c.validate();
    const double sign = c.call ? 1. : -1.;
    const double m = log_ratio(c.spot,c.strike)+(c.rate-c.dividend)*c.years;
    const double w = c.vol*std::sqrt(c.years);
    return std::exp(-c.rate*c.years)*(w == 0 ? double(sign*m > 0) : cdf(sign*(m/w-w/2)));
}
}
