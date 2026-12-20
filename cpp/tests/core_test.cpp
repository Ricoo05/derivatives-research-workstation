#include "derivws/pricing.hpp"
#include <cmath>
#include <iostream>
int main() {
    derivws::Contract c{100,100,1,.05,0,.2,true};
    const double tiny_vol=derivws::price({100,100,1,0,0,1e-18,true});
    if (std::abs(tiny_vol/3.989422804014327e-17-1)>1e-14) return 1;
    const double tiny_scale=derivws::price({1e-200,1e-200,1,0,0,.2,true});
    if (std::abs(tiny_scale/1e-200-0.07965567455405796)>1e-14) return 1;
    const double price=derivws::price(c);
    const auto one=derivws::monte_carlo(c,100000,42,true,1);
    const auto four=derivws::monte_carlo(c,100000,42,true,4);
    if (std::abs(price-10.450583572185565)>1e-11 || one.value!=four.value ||
        one.standard_error!=four.standard_error || std::abs(price-one.value)>5*one.standard_error) return 1;
    // Heston QE-M against the Fourier price (Python heston_calls), within sampling and bias tolerance.
    const derivws::HestonParameters h{2,.04,.35,-.65,.05};
    const derivws::Contract hc{100,100,1,.03,.01,.2,true};
    const auto heston_one=derivws::heston_monte_carlo(hc,h,64,200000,7,1);
    const auto heston_four=derivws::heston_monte_carlo(hc,h,64,200000,7,4);
    if (heston_one.value!=heston_four.value || heston_one.standard_error!=heston_four.standard_error) return 2;
    if (std::abs(heston_one.value-8.928538231814054)>5*heston_one.standard_error+0.01) return 3;
    // Zero vol of vol reduces Heston to time-dependent Black-Scholes; with v0=theta it is Black-Scholes.
    const auto flat=derivws::heston_monte_carlo(hc,{1.5,.04,0,0,.04},16,200000,3,2);
    if (std::abs(flat.value-derivws::price(hc))>5*flat.standard_error) return 4;
    // Geometric control variate: pricing the geometric payoff itself must be exact, and one fixing at T is European.
    const derivws::Contract ac{100,100,1,.05,.01,.25,true};
    if (std::abs(derivws::geometric_asian({100,100,1,.05,.01,.25,true},1)-derivws::price(ac))>1e-12) return 5;
    const auto plain=derivws::asian_monte_carlo(ac,12,200000,9,1,false);
    const auto controlled=derivws::asian_monte_carlo(ac,12,200000,9,3,true);
    const auto controlled_one=derivws::asian_monte_carlo(ac,12,200000,9,1,true);
    if (controlled.value!=controlled_one.value) return 6;
    if (controlled.standard_error*5>plain.standard_error) return 7;
    if (std::abs(plain.value-controlled.value)>5*plain.standard_error) return 8;
    std::cout << "Analytical reference, statistical accuracy and thread determinism passed\n";
}
