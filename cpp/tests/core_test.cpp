#include "finos/pricing.hpp"
#include <cmath>
#include <iostream>
int main() {
    finos::Contract c{100,100,1,.05,0,.2,true};
    const double price=finos::price(c);
    const auto one=finos::monte_carlo(c,100000,42,true,1);
    const auto four=finos::monte_carlo(c,100000,42,true,4);
    if (std::abs(price-10.450583572185565)>1e-11 || one.value!=four.value ||
        one.standard_error!=four.standard_error || std::abs(price-one.value)>5*one.standard_error) return 1;
    std::cout << "Analytical reference, statistical accuracy and thread determinism passed\n";
}
