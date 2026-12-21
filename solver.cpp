// solver.cpp — implementation of the 2-D finite-volume Euler solver
#include "solver.hpp"
#include "npy.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace euler {

Solver::Solver(const CaseDef& cd, const RunOptions& o) : c(cd), opt(o), nx(cd.nx), ny(cd.ny) {
    dx = (c.x1 - c.x0) / nx;
    dy = (c.y1 - c.y0) / ny;
    if (c.diagonal && (nx != ny || std::fabs(dx - dy) > 1e-14))
        throw std::runtime_error("diagonal boundary treatment needs a square grid with dx = dy");
    const size_t n = size_t(nx + 2 * ng) * size_t(ny + 2 * ng);
    U_.assign(n, {0, 0, 0, 0});
    U1_ = U_;
    rhs_ = U_;
    W_.assign(n, {1, 0, 0, 1});
    Fx_.assign(size_t(nx + 1) * ny, {0, 0, 0, 0});
    Fy_.assign(size_t(nx) * (ny + 1), {0, 0, 0, 0});
}

// Cell averages of the initial data by sub-sampling (handles discontinuities
// that cut through cells — circles, diagonals).
void Solver::initialise() {
    const int s = std::max(1, c.subsample);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            Vec4 acc{0, 0, 0, 0};
            for (int b = 0; b < s; ++b)
                for (int a = 0; a < s; ++a) {
                    const double x = c.x0 + (i + (a + 0.5) / s) * dx;
                    const double y = c.y0 + (j + (b + 0.5) / s) * dy;
                    acc = acc + to_cons(c.init(x, y));
                }
            U_[idx(i, j)] = (1.0 / (s * s)) * acc;
            if (c.init_cell) c.init_cell(i, j, xc(i), yc(j), U_[idx(i, j)]);
        }
    if (c.noise > 0) {
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> d(-1.0, 1.0);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Vec4& u = U_[idx(i, j)];
                u[0] *= 1.0 + c.noise * d(rng);
                u[1] *= 1.0 + c.noise * d(rng);
                u[2] += c.noise * u[0] * d(rng);
            }
    }
    apply_bc(U_);
}

void Solver::fill_ghost_side(std::vector<Vec4>& U, const BC& bc, int side) const {
    // side: 0 left, 1 right, 2 bottom, 3 top
    for (int g = 1; g <= ng; ++g) {
        if (side < 2) {
            const int ig = side == 0 ? -g : nx - 1 + g;           // ghost column
            const int im = side == 0 ? g - 1 : nx - g;            // mirror column
            const int ip = side == 0 ? nx - g : g - 1;            // periodic partner
            for (int j = 0; j < ny; ++j) {
                Vec4& G = U[idx(ig, j)];
                switch (bc.type) {
                    case BCType::TRANSMISSIVE: G = U[idx(side == 0 ? 0 : nx - 1, j)]; break;
                    case BCType::REFLECTIVE:   G = U[idx(im, j)]; G[1] = -G[1]; break;
                    case BCType::PERIODIC:     G = U[idx(ip, j)]; break;
                    case BCType::DIRICHLET:    G = to_cons(bc.state(xc(ig), yc(j))); break;
                }
            }
        } else {
            const int jg = side == 2 ? -g : ny - 1 + g;
            const int jm = side == 2 ? g - 1 : ny - g;
            const int jp = side == 2 ? ny - g : g - 1;
            for (int i = -ng; i < nx + ng; ++i) {
                Vec4& G = U[idx(i, jg)];
                switch (bc.type) {
                    case BCType::TRANSMISSIVE: G = U[idx(i, side == 2 ? 0 : ny - 1)]; break;
                    case BCType::REFLECTIVE:   G = U[idx(i, jm)]; G[2] = -G[2]; break;
                    case BCType::PERIODIC:     G = U[idx(i, jp)]; break;
                    case BCType::DIRICHLET:    G = to_cons(bc.state(xc(i), yc(jg))); break;
                }
            }
        }
    }
}

void Solver::apply_bc(std::vector<Vec4>& U) const {
    if (c.diagonal) {
        // ghost (i, j) takes the value of the interior cell on the same diagonal k = i + j
        const int N = nx;
        for (int j = -ng; j < ny + ng; ++j)
            for (int i = -ng; i < nx + ng; ++i) {
                if (i >= 0 && i < nx && j >= 0 && j < ny) continue;
                const int k = std::clamp(i + j, 0, 2 * N - 2);
                const int ii = std::min(k, N - 1), jj = k - ii;
                U[idx(i, j)] = U[idx(ii, jj)];
            }
        return;
    }
    fill_ghost_side(U, c.left, 0);
    fill_ghost_side(U, c.right, 1);
    fill_ghost_side(U, c.bottom, 2);
    fill_ghost_side(U, c.top, 3);
}

static inline double limit(double a, double b, Limiter lim) {
    if (a * b <= 0.0) return 0.0;
    if (lim == Limiter::MINMOD) return std::fabs(a) < std::fabs(b) ? a : b;
    return 2.0 * a * b / (a + b);                       // van Leer (harmonic)
}

void Solver::reconstruct(const Prim& wmm, const Prim& wm, const Prim& wp, const Prim& wpp,
                         Prim& L, Prim& R) const {
    // face between cells m and p; m-1 = mm, p+1 = pp
    if (opt.order == 1) { L = wm; R = wp; return; }
    auto slope = [this](double a, double b, double c2) { return limit(b - a, c2 - b, opt.limiter); };
    L = {wm.rho + 0.5 * slope(wmm.rho, wm.rho, wp.rho),
         wm.u   + 0.5 * slope(wmm.u,   wm.u,   wp.u),
         wm.v   + 0.5 * slope(wmm.v,   wm.v,   wp.v),
         wm.p   + 0.5 * slope(wmm.p,   wm.p,   wp.p)};
    R = {wp.rho - 0.5 * slope(wm.rho, wp.rho, wpp.rho),
         wp.u   - 0.5 * slope(wm.u,   wp.u,   wpp.u),
         wp.v   - 0.5 * slope(wm.v,   wp.v,   wpp.v),
         wp.p   - 0.5 * slope(wm.p,   wp.p,   wpp.p)};
    if (L.rho <= 0 || L.p <= 0) L = wm;                 // positivity fall-back
    if (R.rho <= 0 || R.p <= 0) R = wp;
}

void Solver::compute_rhs(std::vector<Vec4>& U, std::vector<Vec4>& rhs) {
    apply_bc(U);
    const int NX = nx + 2 * ng, NY = ny + 2 * ng;
#pragma omp parallel for schedule(static)
    for (int k = 0; k < NX * NY; ++k) W_[k] = to_prim(U[k]);

    // x-faces: face i sits between cells i-1 and i
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            Prim L, R;
            reconstruct(W_[idx(i - 2, j)], W_[idx(i - 1, j)], W_[idx(i, j)], W_[idx(i + 1, j)], L, R);
            Fx_[size_t(j) * (nx + 1) + i] = face_flux(L, R, 1.0, 0.0, opt.flux);
        }
    // y-faces: face j sits between cells j-1 and j
#pragma omp parallel for schedule(static)
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i < nx; ++i) {
            Prim L, R;
            reconstruct(W_[idx(i, j - 2)], W_[idx(i, j - 1)], W_[idx(i, j)], W_[idx(i, j + 1)], L, R);
            Fy_[size_t(j) * nx + i] = face_flux(L, R, 0.0, 1.0, opt.flux);
        }

    double r2 = 0;
#pragma omp parallel for schedule(static) reduction(+ : r2)
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const Vec4& fw = Fx_[size_t(j) * (nx + 1) + i];
            const Vec4& fe = Fx_[size_t(j) * (nx + 1) + i + 1];
            const Vec4& fs = Fy_[size_t(j) * nx + i];
            const Vec4& fn = Fy_[size_t(j + 1) * nx + i];
            Vec4& r = rhs[idx(i, j)];
            for (int m = 0; m < 4; ++m) r[m] = -(fe[m] - fw[m]) / dx - (fn[m] - fs[m]) / dy;
            r2 += r[0] * r[0];
        }
    res_norm_ = std::sqrt(r2 / (double(nx) * ny));
}

double Solver::compute_dt() const {
    double smax = 0;
#pragma omp parallel for schedule(static) reduction(max : smax)
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const Prim w = to_prim(U_[idx(i, j)]);
            const double a = sound_speed(w);
            smax = std::max(smax, (std::fabs(w.u) + a) / dx + (std::fabs(w.v) + a) / dy);
        }
    return opt.cfl / smax;
}

void Solver::step(double dt) {
    const size_t n = U_.size();
    if (opt.order == 1) {                                  // forward Euler
        compute_rhs(U_, rhs_);
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < n; ++k) U_[k] = U_[k] + dt * rhs_[k];
    } else {                                               // SSP-RK2 (Heun)
        compute_rhs(U_, rhs_);
        const double res0 = res_norm_;
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < n; ++k) U1_[k] = U_[k] + dt * rhs_[k];
        compute_rhs(U1_, rhs_);
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < n; ++k) U_[k] = 0.5 * (U_[k] + U1_[k] + dt * rhs_[k]);
        res_norm_ = res0;
    }
    t += dt;
    ++iter;
}

double Solver::max_abs_v() const {
    double m = 0;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) m = std::max(m, std::fabs(U_[idx(i, j)][2] / U_[idx(i, j)][0]));
    return m;
}

double Solver::total_mass() const {
    double m = 0;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) m += U_[idx(i, j)][0];
    return m * dx * dy;
}

void Solver::write_npy(const std::string& path) const {
    std::vector<double> buf;
    buf.reserve(size_t(nx) * ny * 4);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const Prim w = to_prim(U_[idx(i, j)]);
            buf.insert(buf.end(), {w.rho, w.u, w.v, w.p});
        }
    write_npy_f64(path, buf, {size_t(ny), size_t(nx), 4});
}

}  // namespace euler
