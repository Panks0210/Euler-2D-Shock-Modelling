"""Reference solutions used to judge the 2-D results.

* exact_riemann   — exact solution of the 1-D Riemann problem (Toro, ch. 4)
* oblique_states  — exact states of the M = 2.9 oblique-shock reflection
* radial_reference — fine-grid 1-D solution of the cylindrically symmetric
                     Euler equations (MUSCL–Hancock + HLLC, geometric source),
                     used as the reference for the cylindrical explosion.
"""
import numpy as np

G = 1.4


# --------------------------------------------------------------------------- exact Riemann
def _f(p, rk, pk):
    ak = np.sqrt(G * pk / rk)
    if p > pk:  # shock
        A, B = 2 / ((G + 1) * rk), (G - 1) / (G + 1) * pk
        f = (p - pk) * np.sqrt(A / (p + B))
        df = np.sqrt(A / (B + p)) * (1 - 0.5 * (p - pk) / (B + p))
    else:  # rarefaction
        f = 2 * ak / (G - 1) * ((p / pk) ** ((G - 1) / (2 * G)) - 1)
        df = 1 / (rk * ak) * (p / pk) ** (-(G + 1) / (2 * G))
    return f, df


def star_state(L, R):
    rL, uL, pL = L
    rR, uR, pR = R
    p = max(1e-8, 0.5 * (pL + pR))
    for _ in range(100):
        fL, dL = _f(p, rL, pL)
        fR, dR = _f(p, rR, pR)
        pn = max(1e-10, p - (fL + fR + uR - uL) / (dL + dR))
        if abs(pn - p) / (0.5 * (pn + p)) < 1e-12:
            p = pn
            break
        p = pn
    u = 0.5 * (uL + uR) + 0.5 * (_f(p, rR, pR)[0] - _f(p, rL, pL)[0])
    return p, u


def exact_riemann(L, R, x, t, x0=0.5):
    """Sample the exact solution at positions x (array) and time t. Returns rho, u, p."""
    rL, uL, pL = L
    rR, uR, pR = R
    ps, us = star_state(L, R)
    aL, aR = np.sqrt(G * pL / rL), np.sqrt(G * pR / rR)
    out = np.zeros((3, len(x)))
    for k, xi in enumerate(x):
        S = (xi - x0) / t if t > 0 else np.sign(xi - x0) * 1e30
        if S <= us:  # left of contact
            if ps > pL:  # left shock
                rs = rL * ((ps / pL + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pL + 1))
                SL = uL - aL * np.sqrt((G + 1) / (2 * G) * ps / pL + (G - 1) / (2 * G))
                w = (rL, uL, pL) if S <= SL else (rs, us, ps)
            else:  # left rarefaction
                rs = rL * (ps / pL) ** (1 / G)
                as_ = aL * (ps / pL) ** ((G - 1) / (2 * G))
                SH, ST = uL - aL, us - as_
                if S <= SH:
                    w = (rL, uL, pL)
                elif S >= ST:
                    w = (rs, us, ps)
                else:
                    c = 2 / (G + 1) + (G - 1) / ((G + 1) * aL) * (uL - S)
                    w = (rL * c ** (2 / (G - 1)), 2 / (G + 1) * (aL + (G - 1) / 2 * uL + S), pL * c ** (2 * G / (G - 1)))
        else:  # right of contact
            if ps > pR:
                rs = rR * ((ps / pR + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pR + 1))
                SR = uR + aR * np.sqrt((G + 1) / (2 * G) * ps / pR + (G - 1) / (2 * G))
                w = (rR, uR, pR) if S >= SR else (rs, us, ps)
            else:
                rs = rR * (ps / pR) ** (1 / G)
                as_ = aR * (ps / pR) ** ((G - 1) / (2 * G))
                SH, ST = uR + aR, us + as_
                if S >= SH:
                    w = (rR, uR, pR)
                elif S <= ST:
                    w = (rs, us, ps)
                else:
                    c = 2 / (G + 1) - (G - 1) / ((G + 1) * aR) * (uR - S)
                    w = (rR * c ** (2 / (G - 1)), 2 / (G + 1) * (-aR + (G - 1) / 2 * uR + S), pR * c ** (2 * G / (G - 1)))
        out[:, k] = w
    return out


# --------------------------------------------------------------------------- oblique shock
def oblique_shock(M1, beta):
    """Post-shock Mach number, flow deflection, density and pressure ratios."""
    Mn = M1 * np.sin(beta)
    r = (G + 1) * Mn**2 / ((G - 1) * Mn**2 + 2)
    pr = 1 + 2 * G / (G + 1) * (Mn**2 - 1)
    theta = np.arctan(2 / np.tan(beta) * (M1**2 * np.sin(beta) ** 2 - 1) / (M1**2 * (G + np.cos(2 * beta)) + 2))
    Mn2 = np.sqrt((1 + (G - 1) / 2 * Mn**2) / (G * Mn**2 - (G - 1) / 2))
    M2 = Mn2 / np.sin(beta - theta)
    return M2, theta, r, pr


def weak_beta(M, theta):
    """Weak-shock wave angle for a given Mach number and deflection (bisection)."""
    lo, hi = np.arcsin(1 / M) + 1e-9, np.radians(64)
    f = lambda b: oblique_shock(M, b)[1] - theta
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def oblique_states(M1=2.9, beta_deg=29.0, x_wall=2.0):
    """States 1 (free stream), 2 (behind incident shock), 3 (behind reflected shock),
    and the shock geometry for the reflection problem on [0,4]x[0,1]."""
    b1 = np.radians(beta_deg)
    s1 = dict(rho=1.0, u=M1, v=0.0, p=1 / G)
    M2, th, r21, p21 = oblique_shock(M1, b1)
    V1 = M1
    vt, vn2 = V1 * np.cos(b1), V1 * np.sin(b1) / r21
    s2 = dict(rho=r21, u=vt * np.cos(b1) + vn2 * np.sin(b1), v=-vt * np.sin(b1) + vn2 * np.cos(b1), p=p21 / G)
    b2 = weak_beta(M2, th)
    _, _, r32, p32 = oblique_shock(M2, b2)
    V2 = np.hypot(s2["u"], s2["v"])
    s3 = dict(rho=s2["rho"] * r32, u=None, v=0.0, p=s2["p"] * p32)
    # speed behind reflected shock: tangential component conserved
    vt2 = V2 * np.cos(b2)
    vn3 = V2 * np.sin(b2) / r32
    s3["u"] = np.hypot(vt2, vn3)
    ang_ref = b2 - th  # reflected shock angle measured from the wall
    return s1, s2, s3, b1, ang_ref, x_wall


def oblique_exact_line(x, y, **kw):
    """Exact pressure/density along a horizontal line y."""
    s1, s2, s3, b1, br, xw = oblique_states(**kw)
    x_inc = xw - y / np.tan(b1)  # incident shock crossing of line y
    x_ref = xw + y / np.tan(br)  # reflected shock crossing
    p = np.where(x < x_inc, s1["p"], np.where(x < x_ref, s2["p"], s3["p"]))
    r = np.where(x < x_inc, s1["rho"], np.where(x < x_ref, s2["rho"], s3["rho"]))
    return r, p


# --------------------------------------------------------------------------- radial reference
def _hllc(rL, uL, pL, rR, uR, pR):
    aL, aR = np.sqrt(G * pL / rL), np.sqrt(G * pR / rR)
    EL = pL / (G - 1) + 0.5 * rL * uL**2
    ER = pR / (G - 1) + 0.5 * rR * uR**2
    SL = np.minimum(uL - aL, uR - aR)
    SR = np.maximum(uL + aL, uR + aR)
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))
    FL = np.array([rL * uL, rL * uL**2 + pL, (EL + pL) * uL])
    FR = np.array([rR * uR, rR * uR**2 + pR, (ER + pR) * uR])
    UL = np.array([rL, rL * uL, EL])
    UR = np.array([rR, rR * uR, ER])

    def ustar(r, u, p, E, S):
        c = r * (S - u) / (S - Ss)
        return np.array([c, c * Ss, c * (E / r + (Ss - u) * (Ss + p / (r * (S - u))))])

    UsL, UsR = ustar(rL, uL, pL, EL, SL), ustar(rR, uR, pR, ER, SR)
    F = np.where(SL >= 0, FL, np.where(Ss >= 0, FL + SL * (UsL - UL), np.where(SR > 0, FR + SR * (UsR - UR), FR)))
    return F


def radial_reference(R=1.0, n=4000, t_end=0.25, r0=0.4, inner=(1.0, 1.0), outer=(0.125, 0.1), cfl=0.4):
    """Cylindrically symmetric Euler: U_t + F_r = -(1/r) [rho u, rho u^2, (E+p) u].
    Second-order MUSCL (minmod) + SSP-RK2, HLLC flux, reflective axis."""
    dr = R / n
    rc = (np.arange(n) + 0.5) * dr
    rho = np.where(rc <= r0, inner[0], outer[0])
    p = np.where(rc <= r0, inner[1], outer[1])
    U = np.array([rho, 0 * rho, p / (G - 1)])

    def prim(U):
        r = U[0]
        u = U[1] / r
        return r, u, (G - 1) * (U[2] - 0.5 * r * u**2)

    def rhs(U):
        r, u, pp = prim(U)
        W = np.array([r, u, pp])
        Wg = np.concatenate([W[:, 1::-1] * np.array([[1], [-1], [1]]), W, W[:, -1:], W[:, -1:]], axis=1)
        d1 = Wg[:, 1:-1] - Wg[:, :-2]
        d2 = Wg[:, 2:] - Wg[:, 1:-1]
        s = np.where(d1 * d2 > 0, np.where(np.abs(d1) < np.abs(d2), d1, d2), 0.0)
        Wc = Wg[:, 1:-1]
        WL = (Wc + 0.5 * s)[:, :-1]
        WR = (Wc - 0.5 * s)[:, 1:]
        F = _hllc(WL[0], WL[1], WL[2], WR[0], WR[1], WR[2])  # faces between ghost..cells
        dF = (F[:, 1:] - F[:, :-1]) / dr
        S = -np.array([r * u, r * u**2, (U[2] + pp) * u]) / rc
        return -dF + S

    t = 0.0
    while t < t_end - 1e-14:
        r, u, pp = prim(U)
        dt = cfl * dr / np.max(np.abs(u) + np.sqrt(G * pp / r))
        dt = min(dt, t_end - t)
        U1 = U + dt * rhs(U)
        U = 0.5 * (U + U1 + dt * rhs(U1))
        t += dt
    r, u, pp = prim(U)
    return rc, r, u, pp
