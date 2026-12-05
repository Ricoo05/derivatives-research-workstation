#pragma once
#include <cstdint>
namespace finos {
struct Contract {
    double spot, strike, years, rate, dividend, vol;
    bool call;
    void validate() const;
};
double price(const Contract& c);
double digital(const Contract& c);
struct Estimate { double value, standard_error; };
Estimate monte_carlo(const Contract& c, std::uint64_t paths, std::uint64_t seed, bool antithetic, unsigned threads);
}
