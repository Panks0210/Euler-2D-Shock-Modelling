// cases.cpp — 2-D test problems extending the 1-D shock-modelling study
//
//  1-D study (IISc, Apr 2025)      2-D extension here
//  ---------------------------     ------------------------------------------------------
//  Test 1: steady contact          contact_x  (grid-aligned, reproduces 1-D)
//                                  contact_diag (same contact rotated 45° to the grid)
//  Test 2: steady M = 2 shock      shock_x, shock_diag
//                                  oblique    (Yee's M = 2.9 oblique-shock reflection, steady)
//                                  carbuncle  (perturbed steady normal shock, M = 20)
//  Test 3: modified Sod tube       sod_x, sod_diag
//                                  explosion  (cylindrical Sod, Toro §17.1)
//  —                               riemann3   (Lax–Liu 2-D Riemann problem, configuration 3)
#include "cases.hpp"
#include <cmath>
#include <stdexcept>

namespace euler {

static double get(const Params& p, const std::string& k, double def) {
    auto it = p.find(k);
    return it == p.end() ? def : it->second;
}

// Rankine–Hugoniot post-shock state for a normal shock (upstream rho=1, u_n=1)
static void normal_shock(double M, double& r1, double& u1, double& p1,
                         double& r2, double& u2, double& p2) {
    const double g = GAMMA;
    r1 = 1.0; u1 = 1.0; p1 = r1 * u1 * u1 / (g * M * M);
    r2 = r1 * (g + 1.0) * M * M / ((g - 1.0) * M * M + 2.0);
    u2 = u1 * r1 / r2;
    p2 = p1 * (1.0 + 2.0 * g / (g + 1.0) * (M * M - 1.0));
}

static BC transmissive() { return BC{BCType::TRANSMISSIVE, nullptr}; }
static BC periodic()     { return BC{BCType::PERIODIC, nullptr}; }
static BC wall()         { return BC{BCType::REFLECTIVE, nullptr}; }
static BC fixed(Prim w)  { return BC{BCType::DIRICHLET, [w](double, double) { return w; }}; }

// A 1-D Riemann problem placed either along x (aligned) or along the diagonal x + y = 1.
// un is the velocity normal to the discontinuity.
static CaseDef riemann_1d(const std::string& name, bool diag, Prim L, Prim R, double tend, int n) {
    CaseDef c;
    c.name = name;
    c.tend = tend;
    if (!diag) {
        c.x0 = 0; c.x1 = 1; c.nx = n;
        c.y0 = 0; c.y1 = 4.0 / n; c.ny = 4;        // a thin strip: 4 cells across
        c.left = c.right = transmissive();
        c.bottom = c.top = periodic();
        c.init = [L, R](double x, double) { return x <= 0.5 ? L : R; };
        c.subsample = 1;
    } else {
        c.x0 = 0; c.x1 = 1; c.nx = n;
        c.y0 = 0; c.y1 = 1; c.ny = n;
        c.diagonal = true;
        const double s = 1.0 / std::sqrt(2.0);
        const Prim Ld{L.rho, L.u * s, L.u * s, L.p}, Rd{R.rho, R.u * s, R.u * s, R.p};
        c.init = [Ld, Rd](double x, double y) { return x + y <= 1.0 ? Ld : Rd; };
        c.subsample = 8;
    }
    return c;
}

CaseDef make_case(const std::string& name, const Params& p) {
    const double g = GAMMA;

    // ---------------- Test 1: stationary contact (rho 1.4 | 1.0, u = 0, p = 1)
    if (name == "contact_x" || name == "contact_diag") {
        const int n = int(get(p, "n", 100));
        return riemann_1d(name, name == "contact_diag", {1.4, 0, 0, 1}, {1.0, 0, 0, 1},
                          get(p, "tend", 1.0), n);
    }
    // ---------------- Test 2: stationary normal shock, M = 2
    if (name == "shock_x" || name == "shock_diag") {
        const int n = int(get(p, "n", 100));
        double r1, u1, p1, r2, u2, p2;
        normal_shock(get(p, "mach", 2.0), r1, u1, p1, r2, u2, p2);
        return riemann_1d(name, name == "shock_diag", {r1, u1, 0, p1}, {r2, u2, 0, p2},
                          get(p, "tend", 2.0), n);
    }
    // ---------------- Test 3: modified Sod (Toro test 1)
    if (name == "sod_x" || name == "sod_diag") {
        const int n = int(get(p, "n", 100));
        return riemann_1d(name, name == "sod_diag", {1.0, 0.75, 0, 1.0}, {0.125, 0, 0, 0.1},
                          get(p, "tend", 0.2), n);
    }

    // ---------------- Oblique-shock reflection (Yee, Warming & Harten 1985)
    // M = 2.9 free stream, incident shock at 29° entering through the top boundary,
    // reflecting from the wall y = 0 at x = 2.
    if (name == "oblique") {
        CaseDef c;
        c.name = name;
        const int n = int(get(p, "n", 60));          // cells across the unit height
        c.x0 = 0; c.x1 = 4; c.nx = 4 * n;
        c.y0 = 0; c.y1 = 1; c.ny = n;
        const double M1 = 2.9, beta = 29.0 * M_PI / 180.0;
        const Prim w1{1.0, M1, 0.0, 1.0 / g};         // a = 1
        const double Mn = M1 * std::sin(beta);
        const double r2 = (g + 1.0) * Mn * Mn / ((g - 1.0) * Mn * Mn + 2.0);
        const double p2 = w1.p * (1.0 + 2.0 * g / (g + 1.0) * (Mn * Mn - 1.0));
        const double vt = M1 * std::cos(beta), vn2 = M1 * std::sin(beta) / r2;
        const Prim w2{r2, vt * std::cos(beta) + vn2 * std::sin(beta),
                      -vt * std::sin(beta) + vn2 * std::cos(beta), p2};
        const double xs = 2.0 - 1.0 / std::tan(beta);   // where the shock enters at y = 1
        c.left = fixed(w1);
        c.right = transmissive();
        c.bottom = wall();
        c.top = BC{BCType::DIRICHLET, [w1, w2, xs](double x, double) { return x < xs ? w1 : w2; }};
        c.init = [w1](double, double) { return w1; };
        c.subsample = 1;
        c.steady = true;
        c.maxit = int(get(p, "maxit", 60000));
        c.tol = get(p, "tol", 1e-7);
        return c;
    }

    // ---------------- Cylindrical explosion (Toro, §17.1)
    if (name == "explosion") {
        CaseDef c;
        c.name = name;
        const int n = int(get(p, "n", 400));
        c.x0 = -1; c.x1 = 1; c.nx = n;
        c.y0 = -1; c.y1 = 1; c.ny = n;
        c.tend = get(p, "tend", 0.25);
        c.left = c.right = c.bottom = c.top = transmissive();
        c.init = [](double x, double y) {
            return x * x + y * y <= 0.16 ? Prim{1.0, 0, 0, 1.0} : Prim{0.125, 0, 0, 0.1};
        };
        c.subsample = 8;
        return c;
    }

    // ---------------- 2-D Riemann problem, Lax–Liu configuration 3 (four shocks)
    if (name == "riemann3") {
        CaseDef c;
        c.name = name;
        const int n = int(get(p, "n", 400));
        c.nx = c.ny = n;
        c.tend = get(p, "tend", 0.3);
        c.left = c.right = c.bottom = c.top = transmissive();
        c.init = [](double x, double y) {
            if (x > 0.5 && y > 0.5) return Prim{1.5, 0.0, 0.0, 1.5};
            if (x <= 0.5 && y > 0.5) return Prim{0.5323, 1.206, 0.0, 0.3};
            if (x <= 0.5 && y <= 0.5) return Prim{0.138, 1.206, 1.206, 0.029};
            return Prim{0.5323, 0.0, 1.206, 0.3};
        };
        c.subsample = 1;
        return c;
    }

    // ---------------- Steady-shock instability ("carbuncle") test
    // A grid-aligned steady normal shock with one intermediate cell (ε) and a
    // tiny random perturbation; y-periodic (Dumbser, Moschetta & Gressier 2004).
    if (name == "carbuncle") {
        CaseDef c;
        c.name = name;
        const int n = int(get(p, "n", 25));
        const double M = get(p, "mach", 20.0), eps = get(p, "eps", 0.4);
        c.x0 = 0; c.x1 = 1; c.nx = n;
        c.y0 = 0; c.y1 = 1; c.ny = n;
        double r1, u1, p1, r2, u2, p2;
        normal_shock(M, r1, u1, p1, r2, u2, p2);
        const Prim w1{r1, u1, 0, p1}, w2{r2, u2, 0, p2};
        const int is = n / 2;
        const double xs = (is + 0.5) / n;
        c.left = fixed(w1);
        c.right = fixed(w2);
        c.bottom = c.top = periodic();
        c.init = [w1, w2, xs](double x, double) { return x < xs ? w1 : w2; };
        c.init_cell = [is, eps, w1, w2](int i, int, double, double, Vec4& U) {
            if (i == is) U = (1.0 - eps) * to_cons(w1) + eps * to_cons(w2);
        };
        c.subsample = 1;
        c.steady = true;
        c.maxit = int(get(p, "maxit", 20000));
        c.tol = 0.0;                                  // run the full iteration count
        c.noise = get(p, "noise", 1e-6);
        return c;
    }

    // ---------------- Quirk's odd–even decoupling test (Quirk 1994)
    // A Mach-6 shock running down a straight channel aligned with the grid;
    // a 1e-3 density perturbation on the centre-line row seeds the instability
    // (Quirk perturbs the centre-line grid; on a Cartesian grid we perturb the data).
    if (name == "quirk") {
        CaseDef c;
        c.name = name;
        const int ny = int(get(p, "n", 20));
        const double Ms = get(p, "mach", 6.0);
        const double h = 1.0 / ny;
        c.ny = ny; c.y0 = 0; c.y1 = 1;
        c.nx = int(get(p, "nx", 40 * ny)); c.x0 = 0; c.x1 = c.nx * h;
        c.tend = get(p, "tend", 4.0);
        const Prim w1{1.0, 0.0, 0.0, 1.0 / g};                     // quiescent gas, a = 1
        const double r2 = (g + 1.0) * Ms * Ms / ((g - 1.0) * Ms * Ms + 2.0);
        const double p2 = w1.p * (1.0 + 2.0 * g / (g + 1.0) * (Ms * Ms - 1.0));
        const Prim w2{r2, Ms * (1.0 - 1.0 / r2), 0.0, p2};
        const double xs = get(p, "xs", 2.0);
        const double amp = get(p, "amp", 1e-3);
        c.left = fixed(w2);
        c.right = transmissive();
        c.bottom = c.top = wall();
        c.init = [w1, w2, xs](double x, double) { return x < xs ? w2 : w1; };
        c.init_cell = [ny, amp](int, int j, double, double, Vec4& U) {
            if (j == ny / 2) U = (1.0 + amp) * U;
        };
        c.subsample = 1;
        return c;
    }

    throw std::runtime_error("unknown case: " + name);
}

}  // namespace euler
