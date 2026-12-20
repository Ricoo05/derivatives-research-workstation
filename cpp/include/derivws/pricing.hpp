#pragma once
#include <cstdint>
namespace derivws {
struct Contract {
    double spot, strike, years, rate, dividend, vol;
    bool call;
    void validate() const;
};
double price(const Contract& c);
double digital(const Contract& c);
struct Estimate { double value, standard_error; };
Estimate monte_carlo(const Contract& c, std::uint64_t paths, std::uint64_t seed, bool antithetic, unsigned threads);
struct HestonParameters {
    double kappa, theta, xi, rho, v0;
    void validate() const;
};
// Heston European option by Andersen QE with martingale correction. Contract.vol is ignored.
Estimate heston_monte_carlo(const Contract& c, const HestonParameters& h, unsigned steps, std::uint64_t paths,
                            std::uint64_t seed, unsigned threads);
// Discretely monitored Asian options on equally spaced fixings T/n, 2T/n, ..., T.
double geometric_asian(const Contract& c, unsigned fixings);
Estimate asian_monte_carlo(const Contract& c, unsigned fixings, std::uint64_t paths, std::uint64_t seed,
                           unsigned threads, bool control_variate);
}
