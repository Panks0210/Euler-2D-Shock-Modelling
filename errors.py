"""L1 density errors against the reference solutions (prints a markdown table)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from plot_all import SCHEMES, LABEL, load, grid, profile  # noqa: E402
from references import exact_riemann, oblique_exact_line, radial_reference  # noqa: E402


def sod_err(case, s, o=1):
    x, rho, _, _ = profile(case, s, o)
    ex = exact_riemann((1.0, 0.75, 1.0), (0.125, 0.0, 0.1), x, 0.2)[0]
    return np.mean(np.abs(rho - ex))


def oblique_err(s):
    d, m = load("oblique", s)
    x, y = grid(m)
    X, Y = np.meshgrid(x, y)
    _, pe = oblique_exact_line(X.ravel(), Y.ravel())
    return np.mean(np.abs(d[:, :, 3].ravel() - pe))


def explosion_err(s, o, ref):
    rc, rr = ref
    d, m = load("explosion", s, o)
    x, y = grid(m)
    X, Y = np.meshgrid(x, y)
    R = np.hypot(X, Y)
    sel = R < 0.95
    return np.mean(np.abs(d[:, :, 0][sel] - np.interp(R[sel], rc, rr)))


if __name__ == "__main__":
    rc, rr, _, _ = radial_reference(n=4000)
    print("| Scheme | Sod aligned o1 | Sod 45° o1 | Sod 45° o2 | Oblique p (o1) | Explosion o1 | Explosion o2 |")
    print("|---|---|---|---|---|---|---|")
    for s in SCHEMES:
        print(f"| {LABEL[s]} | {sod_err('sod_x', s):.4f} | {sod_err('sod_diag', s):.4f} | "
              f"{sod_err('sod_diag', s, 2):.4f} | {oblique_err(s):.4f} | "
              f"{explosion_err(s, 1, (rc, rr)):.4f} | {explosion_err(s, 2, (rc, rr)):.4f} |")
