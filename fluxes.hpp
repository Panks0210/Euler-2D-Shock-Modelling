// fluxes.hpp — interface numerical fluxes for the 2-D Euler equations
//
// Every scheme is written once, for a 1-D problem in a face-aligned frame:
//   un = normal velocity, ut = tangential velocity (passively advected).
// The 2-D flux through a face with unit normal (nx, ny) is obtained by
// rotating the left/right states into that frame, evaluating the 1-D
// flux, and rotating the momentum components back (rotational invariance
// of the Euler equations).
//
// Schemes (same set as the 1-D study):
//   SW   — Steger–Warming flux-vector splitting (eigenvalue splitting)
//   VL   — Van Leer flux-vector splitting (Mach-number splitting)
//   KFVS — Kinetic flux-vector splitting (half-range Maxwellian moments)
//   ROE  — Roe approximate Riemann solver (+ Harten–Hyman entropy fix)
//
#pragma once
#include "gas.hpp"
#include <algorithm>
#include <string>
#include <stdexcept>

namespace euler {

enum class Scheme { SW, VL, KFVS, ROE };
enum class EntropyFix { NONE, HARTEN_HYMAN };

inline Scheme parse_scheme(const std::string& s) {
    if (s == "sw")   return Scheme::SW;
    if (s == "vl")   return Scheme::VL;
    if (s == "kfvs") return Scheme::KFVS;
    if (s == "roe")  return Scheme::ROE;
    throw std::runtime_error("unknown scheme: " + s + " (use sw|vl|kfvs|roe)");
}

// State in the face-normal frame.
struct Local { double rho, un, ut, p; };

// Physical flux in the face frame: [mass, normal mom., tangential mom., energy]
inline Vec4 physical_flux(const Local& w) {
    const double E = w.p / (GAMMA - 1.0) + 0.5 * w.rho * (w.un * w.un + w.ut * w.ut);
    const double m = w.rho * w.un;
    return {m, m * w.un + w.p, m * w.ut, (E + w.p) * w.un};
}

// ---------------------------------------------------------------- Steger–Warming
// G± = R Λ± R^{-1} U, written in closed form (Steger & Warming 1981).
inline Vec4 sw_split(const Local& w, int sign) {
    const double g = GAMMA;
    const double a = std::sqrt(g * w.p / w.rho);
    const double u = w.un, v = w.ut;
    auto part = [sign](double lam) { return 0.5 * (lam + sign * std::fabs(lam)); };
    const double l1 = part(u - a), l2 = part(u), l4 = part(u + a);
    const double c = w.rho / (2.0 * g);
    return {
        c * (2.0 * (g - 1.0) * l2 + l1 + l4),
        c * (2.0 * (g - 1.0) * l2 * u + l1 * (u - a) + l4 * (u + a)),
        c * (2.0 * (g - 1.0) * l2 + l1 + l4) * v,
        c * ((g - 1.0) * l2 * (u * u + v * v)
             + 0.5 * l1 * ((u - a) * (u - a) + v * v)
             + 0.5 * l4 * ((u + a) * (u + a) + v * v)
             + (3.0 - g) * (l1 + l4) * a * a / (2.0 * (g - 1.0)))};
}

// ---------------------------------------------------------------- Van Leer
inline Vec4 vl_split(const Local& w, int sign) {
    const double g = GAMMA;
    const double a = std::sqrt(g * w.p / w.rho);
    const double M = w.un / a;
    if (M >= 1.0)  return sign > 0 ? physical_flux(w) : Vec4{0, 0, 0, 0};
    if (M <= -1.0) return sign > 0 ? Vec4{0, 0, 0, 0} : physical_flux(w);
    const double fm = sign * 0.25 * w.rho * a * (M + sign) * (M + sign);
    const double q = (g - 1.0) * w.un + sign * 2.0 * a;
    return {fm,
            fm * q / g,
            fm * w.ut,
            fm * (q * q / (2.0 * (g * g - 1.0)) + 0.5 * w.ut * w.ut)};
}

// ---------------------------------------------------------------- KFVS
// Half-range moments of the Maxwellian (Mandal & Deshpande 1994):
//   G± = A± [ρu, p+ρu², ρuv, (ρE+p)u] ± B [ρ, ρu, ρv, p/2 + ρE]
//   β = ρ/(2p), s = u√β, A± = (1 ± erf s)/2, B = exp(−s²)/(2√(πβ))
inline Vec4 kfvs_split(const Local& w, int sign) {
    const double beta = w.rho / (2.0 * w.p);
    const double s = w.un * std::sqrt(beta);
    const double A = 0.5 * (1.0 + sign * std::erf(s));
    const double B = std::exp(-s * s) / (2.0 * std::sqrt(M_PI * beta));
    const double E = w.p / (GAMMA - 1.0) + 0.5 * w.rho * (w.un * w.un + w.ut * w.ut);
    const Vec4 F = physical_flux(w);
    const Vec4 D = {w.rho, w.rho * w.un, w.rho * w.ut, 0.5 * w.p + E};
    return {A * F[0] + sign * B * D[0],
            A * F[1] + sign * B * D[1],
            A * F[2] + sign * B * D[2],
            A * F[3] + sign * B * D[3]};
}

// ---------------------------------------------------------------- Roe
inline Vec4 roe_flux(const Local& L, const Local& R, EntropyFix fix) {
    const double g = GAMMA;
    const double sL = std::sqrt(L.rho), sR = std::sqrt(R.rho), sw = 1.0 / (sL + sR);
    const double HL = (L.p / (g - 1.0) + 0.5 * L.rho * (L.un * L.un + L.ut * L.ut) + L.p) / L.rho;
    const double HR = (R.p / (g - 1.0) + 0.5 * R.rho * (R.un * R.un + R.ut * R.ut) + R.p) / R.rho;

    const double rho = sL * sR;
    const double u = (sL * L.un + sR * R.un) * sw;
    const double v = (sL * L.ut + sR * R.ut) * sw;
    const double H = (sL * HL + sR * HR) * sw;
    const double q2 = u * u + v * v;
    const double a = std::sqrt((g - 1.0) * (H - 0.5 * q2));

    const double dr = R.rho - L.rho, du = R.un - L.un, dv = R.ut - L.ut, dp = R.p - L.p;

    // wave strengths
    const double a1 = (dp - rho * a * du) / (2.0 * a * a);
    const double a2 = dr - dp / (a * a);
    const double a3 = rho * dv;
    const double a4 = (dp + rho * a * du) / (2.0 * a * a);

    // wave speeds
    double l1 = std::fabs(u - a), l2 = std::fabs(u), l4 = std::fabs(u + a);
    if (fix == EntropyFix::HARTEN_HYMAN) {   // only the genuinely non-linear fields
        const double aL = std::sqrt(g * L.p / L.rho), aR = std::sqrt(g * R.p / R.rho);
        auto hh = [](double lam, double lamL, double lamR) {
            const double d = std::max({0.0, lam - lamL, lamR - lam});
            const double al = std::fabs(lam);
            return al < d ? 0.5 * (lam * lam / d + d) : al;
        };
        l1 = hh(u - a, L.un - aL, R.un - aR);
        l4 = hh(u + a, L.un + aL, R.un + aR);
    }

    const Vec4 FL = physical_flux(L), FR = physical_flux(R);
    Vec4 D;
    D[0] = l1 * a1 + l2 * a2 + l4 * a4;
    D[1] = l1 * a1 * (u - a) + l2 * a2 * u + l4 * a4 * (u + a);
    D[2] = l1 * a1 * v + l2 * (a2 * v + a3) + l4 * a4 * v;
    D[3] = l1 * a1 * (H - u * a) + l2 * (a2 * 0.5 * q2 + a3 * v) + l4 * a4 * (H + u * a);
    return 0.5 * (FL + FR) - 0.5 * D;
}

// ---------------------------------------------------------------- dispatcher
struct FluxOptions {
    Scheme scheme = Scheme::ROE;
    EntropyFix fix = EntropyFix::HARTEN_HYMAN;
};

inline Vec4 local_flux(const Local& L, const Local& R, const FluxOptions& opt) {
    switch (opt.scheme) {
        case Scheme::SW:   return sw_split(L, +1) + sw_split(R, -1);
        case Scheme::VL:   return vl_split(L, +1) + vl_split(R, -1);
        case Scheme::KFVS: return kfvs_split(L, +1) + kfvs_split(R, -1);
        case Scheme::ROE:  return roe_flux(L, R, opt.fix);
    }
    return {0, 0, 0, 0};
}

// Flux through a face with unit normal (nx, ny), returned in Cartesian components.
inline Vec4 face_flux(const Prim& wl, const Prim& wr, double nx, double ny, const FluxOptions& opt) {
    const Local L{wl.rho, wl.u * nx + wl.v * ny, -wl.u * ny + wl.v * nx, wl.p};
    const Local R{wr.rho, wr.u * nx + wr.v * ny, -wr.u * ny + wr.v * nx, wr.p};
    const Vec4 f = local_flux(L, R, opt);
    return {f[0], f[1] * nx - f[2] * ny, f[1] * ny + f[2] * nx, f[3]};
}

}  // namespace euler
