#include "finos/pricing.hpp"
#include <cmath>
#include <iostream>
int main() {
    finos::Contract c{100,100,1,.05,0,.2,true};
    const double tiny_vol=finos::price({100,100,1,0,0,1e-18,true});
    if (std::abs(tiny_vol/3.989422804014327e-17-1)>1e-14) return 1;
    const double tiny_scale=finos::price({1e-200,1e-200,1,0,0,.2,true});
    if (std::abs(tiny_scale/1e-200-0.07965567455405796)>1e-14) return 1;
    const double price=finos::price(c);
    const auto one=finos::monte_carlo(c,100000,42,true,1);
    const auto four=finos::monte_carlo(c,100000,42,true,4);
    if (std::abs(price-10.450583572185565)>1e-11 || one.value!=four.value ||
        one.standard_error!=four.standard_error || std::abs(price-one.value)>5*one.standard_error) return 1;
    std::cout << "Analytical reference, statistical accuracy and thread determinism passed\n";
}
