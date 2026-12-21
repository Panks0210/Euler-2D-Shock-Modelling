// gas.hpp — ideal-gas state definitions for the 2-D Euler equations
//
//   dU/dt + dF(U)/dx + dG(U)/dy = 0
//   U = [rho, rho u, rho v, rho E]^T
//   F = [rho u, rho u^2 + p, rho u v, (rho E + p) u]^T
//   G = [rho v, rho u v, rho v^2 + p, (rho E + p) v]^T
//
#pragma once
#include <array>
#include <cmath>

namespace euler {

inline double GAMMA = 1.4;            // ratio of specific heats (set once at start-up)

using Vec4 = std::array<double, 4>;   // conserved vector or flux

struct Prim {                         // primitive state
    double rho, u, v, p;
};

inline double sound_speed(const Prim& w) { return std::sqrt(GAMMA * w.p / w.rho); }

inline Vec4 to_cons(const Prim& w) {
    const double E = w.p / (GAMMA - 1.0) + 0.5 * w.rho * (w.u * w.u + w.v * w.v);
    return {w.rho, w.rho * w.u, w.rho * w.v, E};
}

inline Prim to_prim(const Vec4& U) {
    const double rho = U[0];
    const double u = U[1] / rho, v = U[2] / rho;
    const double p = (GAMMA - 1.0) * (U[3] - 0.5 * rho * (u * u + v * v));
    return {rho, u, v, p};
}

inline Vec4 operator+(const Vec4& a, const Vec4& b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]}; }
inline Vec4 operator-(const Vec4& a, const Vec4& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2], a[3]-b[3]}; }
inline Vec4 operator*(double s, const Vec4& a)      { return {s*a[0], s*a[1], s*a[2], s*a[3]}; }

}  // namespace euler
