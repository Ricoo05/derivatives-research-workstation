#include "derivws/pricing.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
namespace derivws {
namespace {
struct Moments {
    std::uint64_t n=0;
    double mean=0, m2=0;
    void add(double x) {
        const double delta=x-mean;
        mean += delta / ++n;
        m2 += delta*(x-mean);
    }
    void merge(const Moments& other) {
        const double delta=other.mean-mean;
        const auto count=n+other.n;
        m2 += other.m2 + delta*delta*(double(n)*other.n/count);
        mean += delta*other.n/count;
        n=count;
    }
};
}
Estimate monte_carlo(const Contract& c, std::uint64_t paths, std::uint64_t seed, bool antithetic, unsigned threads) {
    c.validate();
    if (paths<4 || paths>100000000 || threads<1 || threads>64 || (antithetic && paths%2))
        throw std::invalid_argument("Invalid path count or worker count; antithetic paths must be even");
    const auto observations=paths/(antithetic ? 2 : 1);
    constexpr std::uint64_t chunk=4096;
    std::vector<Moments> blocks((observations+chunk-1)/chunk);
    std::atomic_size_t next{0};
    const double drift=(c.rate-c.dividend-0.5*c.vol*c.vol)*c.years;
    const double scale=c.vol*std::sqrt(c.years), discount=std::exp(-c.rate*c.years);
    auto payoff=[&](double z) {
        const double difference=c.spot*std::exp(drift+scale*z)-c.strike;
        return discount*std::max(0.,c.call ? difference : -difference);
    };
    auto run=[&] {
        for (auto b=next.fetch_add(1); b<blocks.size(); b=next.fetch_add(1)) {
            std::seed_seq keys{unsigned(seed), unsigned(seed>>32), unsigned(b)};
            std::mt19937_64 rng(keys);
            std::normal_distribution<double> normal;
            const auto end=std::min(observations,(b+1)*chunk);
            for(auto i=b*chunk; i<end; ++i) {
                const double z=normal(rng);
                blocks[b].add(antithetic ? (payoff(z)+payoff(-z))/2 : payoff(z));
            }
        }
    };
    {
        std::vector<std::jthread> workers;
        for(unsigned t=1; t<std::min<std::size_t>(threads,blocks.size()); ++t) workers.emplace_back(run);
        run();
    }
    Moments total;
    for(const auto& block:blocks) total.merge(block);
    if (!std::isfinite(total.mean+total.m2)) throw std::range_error("Monte Carlo estimate overflow");
    return {total.mean, std::sqrt(total.m2/(double(total.n)*(total.n-1)))};
}
}
