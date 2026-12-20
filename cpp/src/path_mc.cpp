// Path-dependent and stochastic-volatility Monte Carlo kernels.
// Paths are split into fixed blocks with their own seeded generator, so results are
// identical for any worker count; block moments are merged in block order.
#include "derivws/pricing.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace derivws {
namespace {
struct Moments {
    std::uint64_t n = 0;
    double mean = 0, m2 = 0;
    void add(double x) {
        const double delta = x - mean;
        mean += delta / ++n;
        m2 += delta * (x - mean);
    }
    void merge(const Moments& other) {
        if (!other.n) return;
        const double delta = other.mean - mean;
        const auto count = n + other.n;
        m2 += other.m2 + delta * delta * (double(n) * other.n / count);
        mean += delta * other.n / count;
        n = count;
    }
};

double normal_cdf(double x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

template <class Payoff>
Estimate run_blocks(std::uint64_t paths, std::uint64_t seed, unsigned threads, Payoff payoff) {
    if (paths < 4 || paths > 100000000 || threads < 1 || threads > 64)
        throw std::invalid_argument("Invalid path count or worker count");
    constexpr std::uint64_t chunk = 2048;
    std::vector<Moments> blocks((paths + chunk - 1) / chunk);
    std::atomic_size_t next{0};
    auto run = [&] {
        for (auto b = next.fetch_add(1); b < blocks.size(); b = next.fetch_add(1)) {
            std::seed_seq keys{unsigned(seed), unsigned(seed >> 32), unsigned(b), 0x51u};
            std::mt19937_64 rng(keys);
            const auto end = std::min(paths, (b + 1) * chunk);
            for (auto i = b * chunk; i < end; ++i) blocks[b].add(payoff(rng));
        }
    };
    {
        std::vector<std::jthread> workers;
        for (unsigned t = 1; t < std::min<std::size_t>(threads, blocks.size()); ++t) workers.emplace_back(run);
        run();
    }
    Moments total;
    for (const auto& block : blocks) total.merge(block);
    if (!std::isfinite(total.mean + total.m2)) throw std::range_error("Monte Carlo estimate overflow");
    return {total.mean, std::sqrt(total.m2 / (double(total.n) * (total.n - 1)))};
}
}  // namespace

void HestonParameters::validate() const {
    if (!(kappa >= 0 && theta > 0 && xi >= 0 && rho > -1 && rho < 1 && v0 >= 0) ||
        !std::isfinite(kappa + theta + xi + rho + v0))
        throw std::invalid_argument("Heston parameters need kappa, xi, v0 >= 0, theta > 0 and |rho| < 1");
}

Estimate heston_monte_carlo(const Contract& c, const HestonParameters& h, unsigned steps, std::uint64_t paths,
                            std::uint64_t seed, unsigned threads) {
    c.validate();
    h.validate();
    if (steps < 1 || steps > 10000) throw std::invalid_argument("Use between 1 and 10000 time steps");
    const double dt = c.years / steps;
    const double carry = (c.rate - c.dividend) * dt;
    const double elapsed = h.kappa * dt;
    const double decay = std::exp(-elapsed);
    const double moved = -std::expm1(-elapsed);
    const double time_integral = h.kappa > 0 ? moved / h.kappa : dt;
    const double target = h.theta * moved;
    const double discount = std::exp(-c.rate * c.years);
    // Deterministic variance: integrate exactly over each step.
    const double x = h.kappa * dt;
    const double mean_reverted_time = x < 1e-4 ? dt * x * (.5 - x / 6 + x * x / 24) : dt - time_integral;
    const double variance_scale = h.xi * h.xi * time_integral;
    const double residual_weight = .5 * dt * (1 - h.rho * h.rho);
    const double a_mgf = h.xi > 0 ? (h.rho / h.xi) * (1 + .5 * dt * h.kappa) - .25 * dt * h.rho * h.rho : 0.;

    auto payoff = [&](std::mt19937_64& rng) {
        std::normal_distribution<double> normal;
        std::uniform_real_distribution<double> uniform;
        double log_spot = std::log(c.spot), v = h.v0;
        for (unsigned i = 0; i < steps; ++i) {
            if (h.xi == 0) {
                const double integrated = v * time_integral + h.theta * mean_reverted_time;
                log_spot += carry - .5 * integrated + std::sqrt(integrated) * normal(rng);
                v = decay * v + target;
                continue;
            }
            // Andersen's quadratic-exponential step with martingale correction (QE-M).
            const double carried = decay * v;
            const double mean = carried + target;
            const double psi = mean > 0 ? (variance_scale / mean) * ((carried + .5 * target) / mean) : 0.;
            double following, centered, log_mgf;
            if (psi <= 1.5) {
                const double a = mean * (.5 * psi / (1 + std::sqrt(1 - .5 * psi)));
                const double ab2 = mean - a;
                const double y = 2 * (a_mgf * a);
                if (y >= 1) throw std::domain_error("QE-M variance moment does not exist on this grid. Increase steps.");
                const double normal_part = std::sqrt(a) * normal(rng);
                const double root_ab2 = std::sqrt(ab2);
                following = (root_ab2 + normal_part) * (root_ab2 + normal_part);
                centered = 2 * root_ab2 * normal_part + normal_part * normal_part - a;
                log_mgf = -.5 * (std::log1p(-y) + y) + (a_mgf * ab2) * y / (1 - y);
            } else {
                const double survival = 2 / (psi + 1);
                const double scale = mean / survival;
                const double y = a_mgf * scale;
                if (y >= 1) throw std::domain_error("QE-M variance moment does not exist on this grid. Increase steps.");
                const double u = 1 - uniform(rng);
                following = scale * std::max(std::log(survival) - std::log(u), 0.);
                centered = following - mean;
                log_mgf = std::log1p(survival * y / (1 - y)) - a_mgf * mean;
            }
            const double residual = residual_weight * (v + following);
            log_spot += carry + a_mgf * centered - log_mgf - .5 * residual + std::sqrt(residual) * normal(rng);
            v = following;
        }
        const double difference = std::exp(log_spot) - c.strike;
        return discount * std::max(0., c.call ? difference : -difference);
    };
    return run_blocks(paths, seed, threads, payoff);
}

double geometric_asian(const Contract& c, unsigned fixings) {
    c.validate();
    if (fixings < 1) throw std::invalid_argument("Use at least one fixing");
    const double n = fixings;
    const double mu = std::log(c.spot) + (c.rate - c.dividend - .5 * c.vol * c.vol) * c.years * (n + 1) / (2 * n);
    const double sigma = c.vol * std::sqrt(c.years * (n + 1) * (2 * n + 1) / (6 * n * n));
    const double forward = std::exp(mu + .5 * sigma * sigma);
    const double d1 = (std::log(forward / c.strike) + .5 * sigma * sigma) / sigma;
    const double d2 = d1 - sigma;
    const double discount = std::exp(-c.rate * c.years);
    return c.call ? discount * (forward * normal_cdf(d1) - c.strike * normal_cdf(d2))
                  : discount * (c.strike * normal_cdf(-d2) - forward * normal_cdf(-d1));
}

Estimate asian_monte_carlo(const Contract& c, unsigned fixings, std::uint64_t paths, std::uint64_t seed,
                           unsigned threads, bool control_variate) {
    c.validate();
    if (fixings < 1 || fixings > 10000) throw std::invalid_argument("Use between 1 and 10000 fixings");
    const double dt = c.years / fixings;
    const double drift = (c.rate - c.dividend - .5 * c.vol * c.vol) * dt;
    const double scale = c.vol * std::sqrt(dt);
    const double discount = std::exp(-c.rate * c.years);
    const double geometric_price = control_variate ? geometric_asian(c, fixings) : 0.;
    auto payoff = [&](std::mt19937_64& rng) {
        std::normal_distribution<double> normal;
        double log_spot = std::log(c.spot), sum = 0, log_sum = 0;
        for (unsigned i = 0; i < fixings; ++i) {
            log_spot += drift + scale * normal(rng);
            sum += std::exp(log_spot);
            log_sum += log_spot;
        }
        const double arithmetic = sum / fixings, geometric = std::exp(log_sum / fixings);
        const double sign = c.call ? 1. : -1.;
        double value = discount * std::max(0., sign * (arithmetic - c.strike));
        // Exact geometric Asian control variate with unit coefficient keeps the estimator unbiased.
        if (control_variate) value += geometric_price - discount * std::max(0., sign * (geometric - c.strike));
        return value;
    };
    return run_blocks(paths, seed, threads, payoff);
}
}  // namespace derivws
