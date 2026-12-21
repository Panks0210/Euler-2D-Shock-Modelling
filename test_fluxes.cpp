// test_fluxes.cpp — consistency checks for the interface fluxes
//  1. consistency:          F(U, U) = F_phys(U) for every scheme, for random states
//  2. rotational invariance: x-flux of (u, v) equals y-flux of (v, u) with swapped momenta
//  3. Roe exactness:        a stationary RH shock gives F(L, R) = F(L) = F(R)
#include "../src/fluxes.hpp"
#include <cstdio>
#include <random>

using namespace euler;

static double maxdiff(const Vec4& a, const Vec4& b) {
    double m = 0;
    for (int k = 0; k < 4; ++k) m = std::max(m, std::fabs(a[k] - b[k]) / (1.0 + std::fabs(b[k])));
    return m;
}

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> ur(0.1, 3.0), uv(-3.0, 3.0);
    const Scheme schemes[] = {Scheme::SW, Scheme::VL, Scheme::KFVS, Scheme::ROE};
    const char* names[] = {"SW", "VL", "KFVS", "Roe"};
    int fails = 0;

    for (int s = 0; s < 4; ++s) {
        FluxOptions o{schemes[s], EntropyFix::HARTEN_HYMAN};
        double e1 = 0, e2 = 0;
        for (int n = 0; n < 20000; ++n) {
            const Prim w{ur(rng), uv(rng), uv(rng), ur(rng)};
            const Local lw{w.rho, w.u, w.v, w.p};
            e1 = std::max(e1, maxdiff(face_flux(w, w, 1, 0, o), physical_flux(lw)));

            const Prim l{ur(rng), uv(rng), uv(rng), ur(rng)}, r{ur(rng), uv(rng), uv(rng), ur(rng)};
            const Vec4 fx = face_flux(l, r, 1, 0, o);
            const Vec4 fy = face_flux({l.rho, l.v, l.u, l.p}, {r.rho, r.v, r.u, r.p}, 0, 1, o);
            e2 = std::max(e2, maxdiff({fy[0], fy[2], fy[1], fy[3]}, fx));
        }
        const bool ok = e1 < 1e-12 && e2 < 1e-12;
        fails += !ok;
        std::printf("%-5s consistency err %.2e   rotation err %.2e   %s\n", names[s], e1, e2, ok ? "PASS" : "FAIL");
    }

    // Roe: stationary normal shock at M = 3 is captured exactly by the linearisation
    const double g = GAMMA, M = 3.0;
    const double p1 = 1.0 / (g * M * M), r2 = (g + 1) * M * M / ((g - 1) * M * M + 2);
    const Local L{1.0, 1.0, 0.3, p1}, R{r2, 1.0 / r2, 0.3, p1 * (1 + 2 * g / (g + 1) * (M * M - 1))};
    const Vec4 f = roe_flux(L, R, EntropyFix::NONE);
    const double e3 = std::max(maxdiff(f, physical_flux(L)), maxdiff(f, physical_flux(R)));
    std::printf("Roe   stationary-shock flux err %.2e   %s\n", e3, e3 < 1e-12 ? "PASS" : "FAIL");
    fails += e3 >= 1e-12;
    return fails;
}
