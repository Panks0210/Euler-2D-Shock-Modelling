"""Builds every comparison figure from the solver output in results/ → figures/."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(__file__))
from references import exact_riemann, oblique_exact_line, oblique_states, radial_reference  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

SCHEMES = ["sw", "vl", "kfvs", "roe"]
LABEL = {"sw": "Steger–Warming", "vl": "Van Leer", "kfvs": "KFVS", "roe": "Roe"}
# validated 4-hue set (all-pairs CVD ΔE ≥ 8.3) + line style as secondary encoding
COLOR = {"sw": "#257de0", "vl": "#ec4647", "kfvs": "#f2a600", "roe": "#008a17"}
STYLE = {"sw": (0, (5, 2)), "vl": (0, (6, 2, 1.5, 2)), "kfvs": (0, (1.5, 1.5)), "roe": "-"}
EXACT = dict(color="#1a1a1a", lw=1.3, label="Exact")
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.5,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(case, scheme, order=1):
    base = os.path.join(RES, f"{case}_{scheme}_o{order}")
    with open(base + ".json") as f:
        meta = json.load(f)
    return np.load(base + ".npy"), meta


def grid(meta):
    nx, ny = meta["nx"], meta["ny"]
    dx, dy = (meta["x1"] - meta["x0"]) / nx, (meta["y1"] - meta["y0"]) / ny
    x = meta["x0"] + (np.arange(nx) + 0.5) * dx
    y = meta["y0"] + (np.arange(ny) + 0.5) * dy
    return x, y


def line(ax, x, y, s, **kw):
    ax.plot(x, y, color=COLOR[s], ls=STYLE[s], label=LABEL[s], **kw)


# ----------------------------------------------------------------- 1-D problems on the 2-D grid
def profile(case, scheme, order=1):
    """Returns x_eq, rho, u_n, p along the wave-normal direction.
    Aligned cases: centre row.  Diagonal cases: one cell per diagonal k = i + j,
    mapped to x_eq = 0.5 + ((x + y) - 1)/sqrt(2) so it overlays the 1-D plots."""
    d, m = load(case, scheme, order)
    x, y = grid(m)
    if case.endswith("_x"):
        row = d[m["ny"] // 2]
        return x, row[:, 0], row[:, 1], row[:, 3]
    N = m["nx"]
    k = np.arange(2 * N - 1)
    i = np.minimum(k, N - 1)
    j = k - i
    w = d[j, i]
    xeq = 0.5 + ((x[i] + y[j]) - 1.0) / np.sqrt(2)
    keep = (xeq >= 0) & (xeq <= 1)
    un = (w[:, 1] + w[:, 2]) / np.sqrt(2)
    return xeq[keep], w[keep, 0], un[keep], w[keep, 3]


def riemann_figure(base, L, R, t, title, fname, ylims=None):
    xe = np.linspace(0, 1, 2001)
    ex = exact_riemann(L, R, xe, t) if t > 0 else None
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    for r, (suffix, rowlab) in enumerate([("_x", "Grid-aligned (2-D code, 100 cells)"),
                                          ("_diag", "Rotated 45° to the grid (100 × 100)")]):
        for s in SCHEMES:
            xq, rho, un, p = profile(base + suffix, s)
            for c, q in enumerate([rho, un, p]):
                line(axes[r, c], xq, q, s)
        for c, lab in enumerate([r"Density $\rho$", r"Normal velocity $u_n$", r"Pressure $p$"]):
            ax = axes[r, c]
            ax.plot(xe, ex[[0, 1, 2][c]], zorder=0, **EXACT)
            ax.set_ylabel(lab)
            ax.ticklabel_format(axis="y", useOffset=False)
            if ylims and ylims[c]:
                ax.set_ylim(*ylims[c])
            if r == 1:
                ax.set_xlabel(r"$x$  (diagonal: $0.5 + (x+y-1)/\sqrt{2}$)")
        axes[r, 0].annotate(rowlab, xy=(0, 1.04), xycoords="axes fraction", fontsize=9.5,
                            color=INK, fontweight="bold")
    axes[0, 2].legend(loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def sod_order_figure():
    L, R, t = (1.0, 0.75, 1.0), (0.125, 0.0, 0.1), 0.2
    xe = np.linspace(0, 1, 2001)
    ex = exact_riemann(L, R, xe, t)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, o in zip(axes, [1, 2]):
        ax.plot(xe, ex[0], zorder=0, **EXACT)
        for s in SCHEMES:
            xq, rho, _, _ = profile("sod_diag", s, o)
            line(ax, xq, rho, s)
        ax.set_title("First order (as in the 1-D study)" if o == 1 else "Second order: MUSCL-minmod + SSP-RK2",
                     loc="left")
        ax.set_xlabel(r"$0.5 + (x+y-1)/\sqrt{2}$")
    axes[0].set_ylabel(r"Density $\rho$")
    axes[1].legend(loc="upper right")
    fig.suptitle("Modified Sod tube rotated 45°: effect of spatial order (100 × 100, t = 0.2)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_sod_diag_order.png"))
    plt.close(fig)


# ----------------------------------------------------------------- oblique shock reflection
def oblique_figure():
    fig = plt.figure(figsize=(11, 7.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 0.07, 1.9], hspace=0.7, wspace=0.12,
                          left=0.06, right=0.98, top=0.9, bottom=0.07)
    s1, s2, s3, b1, br, xw = oblique_states()
    levels = np.linspace(0.65, 3.0, 25)
    for k, s in enumerate(SCHEMES):
        d, m = load("oblique", s)
        x, y = grid(m)
        ax = fig.add_subplot(gs[k // 2, k % 2])
        cf = ax.contourf(x, y, d[:, :, 3], levels=levels, cmap=SEQ, extend="both")
        ax.contour(x, y, d[:, :, 3], levels=levels[::2], colors=INK, linewidths=0.35)
        xi = np.array([xw - 1 / np.tan(b1), xw])
        ax.plot(xi, [1, 0], color="#ffffff", lw=0.8, ls=(0, (2, 2)))
        ax.plot([xw, xw + 1 / np.tan(br)], [0, 1], color="#ffffff", lw=0.8, ls=(0, (2, 2)))
        ax.set_aspect("equal")
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 1)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{LABEL[s]}  —  converged in {m['iterations']} iterations", loc="left")
        ax.set_xlabel("x") if k >= 2 else None
        ax.set_ylabel("y")
    cax = fig.add_subplot(gs[2, :])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=np.arange(0.75, 3.01, 0.25))
    cb.set_label("Pressure  (white dashes: exact shock positions)")

    sub = gs[3, :].subgridspec(1, 2, wspace=0.25)
    ax1 = fig.add_subplot(sub[0])
    ax2 = fig.add_subplot(sub[1])
    xe = np.linspace(0, 4, 4001)
    _, pe = oblique_exact_line(xe, 0.5)
    ax1.plot(xe, pe, zorder=0, **EXACT)
    for s in SCHEMES:
        d, m = load("oblique", s)
        x, y = grid(m)
        j = np.searchsorted(y, 0.5)  # rows straddling y = 0.5
        pline = 0.5 * (d[j - 1, :, 3] + d[j, :, 3])
        line(ax1, x, pline, s)
        h = np.genfromtxt(os.path.join(RES, f"oblique_{s}_o1_hist.csv"), delimiter=",", names=True)
        line(ax2, h["iter"], h["rel_residual"], s)
    ax1.set_xlabel("x")
    ax1.set_ylabel("Pressure on y = 0.5")
    ax1.set_title("Pressure through incident and reflected shocks", loc="left")
    ax1.legend(loc="upper left")
    ax2.set_yscale("log")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel(r"$\|R_\rho\|_2 / \|R_\rho\|_2^{(1)}$")
    ax2.set_title("Convergence to steady state (CFL 0.8)", loc="left")
    fig.suptitle("Oblique-shock reflection, M = 2.9, β = 29° (240 × 60, first order)",
                 x=0.01, ha="left", fontsize=12, y=0.98)
    fig.savefig(os.path.join(FIG, "fig5_oblique_shock_reflection.png"))
    plt.close(fig)


# ----------------------------------------------------------------- cylindrical explosion
def explosion_figures():
    rc, rr, ur, pr = radial_reference(n=4000)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4), gridspec_kw=dict(height_ratios=[1, 0.8]))
    levels = np.linspace(0.08, 1.05, 30)
    for k, s in enumerate(SCHEMES):
        d, m = load("explosion", s, 2)
        x, y = grid(m)
        ax = axes[0, k]
        ax.contourf(x, y, d[:, :, 0], levels=levels, cmap=SEQ, extend="both")
        ax.contour(x, y, d[:, :, 0], levels=levels[::2], colors=INK, linewidths=0.3)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(LABEL[s], loc="left")
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        X, Y = np.meshgrid(x, y)
        R = np.hypot(X, Y).ravel()
        a = axes[1, k]
        a.scatter(R, d[:, :, 0].ravel(), s=0.6, color=COLOR[s], alpha=0.35, linewidths=0, rasterized=True,
                  label="all 160 000 cells")
        a.plot(rc, rr, **{**EXACT, "label": "1-D radial reference"})
        a.set_xlim(0, 1)
        a.set_xlabel("r")
        if k == 0:
            a.set_ylabel(r"Density $\rho$")
            a.legend(loc="upper right", markerscale=8)
    fig.suptitle("Cylindrical explosion (2-D Sod), t = 0.25, 400 × 400, second order — "
                 "density field and ρ(r) of every cell", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_explosion_fields.png"))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True)
    for c, o in enumerate([1, 2]):
        for r, (q, ref, lab) in enumerate([(0, rr, r"Density $\rho$"), (3, pr, r"Pressure $p$")]):
            ax = axes[r, c]
            ax.plot(rc, ref, zorder=0, **{**EXACT, "label": "1-D radial reference"})
            for s in SCHEMES:
                d, m = load("explosion", s, o)
                x, y = grid(m)
                j = m["ny"] // 2
                sel = x > 0
                line(ax, x[sel], 0.5 * (d[j - 1, sel, q] + d[j, sel, q]), s)
            ax.set_ylabel(lab)
            ax.set_xlim(0, 1)
            if r == 0:
                ax.set_title("First order" if o == 1 else "Second order (MUSCL-minmod)", loc="left")
            else:
                ax.set_xlabel("r  (cut along y = 0)")
    axes[0, 1].legend(loc="upper right")
    fig.suptitle("Cylindrical explosion: radial cuts against a 4000-cell 1-D radial reference",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_explosion_cuts.png"))
    plt.close(fig)


# ----------------------------------------------------------------- 2-D Riemann config 3
def riemann3_figure():
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    levels = np.linspace(0.1, 1.85, 32)
    for r, o in enumerate([1, 2]):
        for k, s in enumerate(SCHEMES):
            d, m = load("riemann3", s, o)
            x, y = grid(m)
            ax = axes[r, k]
            ax.contourf(x, y, d[:, :, 0], levels=levels, cmap=SEQ, extend="both")
            ax.contour(x, y, d[:, :, 0], levels=levels, colors=INK, linewidths=0.25)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_title(f"{LABEL[s]}  ({'1st' if o == 1 else '2nd'} order)", loc="left")
    fig.suptitle("2-D Riemann problem, Lax–Liu configuration 3 (four shocks): density, 400 × 400, t = 0.3",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_riemann2d_config3.png"))
    plt.close(fig)


# ----------------------------------------------------------------- shock instability
def instability_figure():
    fig = plt.figure(figsize=(11, 9.0))
    gs = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 2.3], hspace=0.55,
                          left=0.07, right=0.98, top=0.92, bottom=0.07)
    levels = np.linspace(0.9, 7.6, 40)
    for k, s in enumerate(SCHEMES):
        d, m = load("quirk", s)
        x, y = grid(m)
        sel = (x > 16) & (x < 30)
        ax = fig.add_subplot(gs[k])
        ax.contourf(x[sel], y, d[:, sel, 0], levels=levels, cmap=SEQ, extend="both")
        ax.contour(x[sel], y, d[:, sel, 0], levels=levels[::2], colors=INK, linewidths=0.3)
        ax.grid(False)
        ax.set_yticks([0, 1])
        ax.set_ylabel("y")
        ax.set_title(LABEL[s], loc="left", pad=3)
        if k < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("x", labelpad=1)
    sub = gs[4].subgridspec(1, 2, wspace=0.25)
    a1 = fig.add_subplot(sub[0])
    for s in SCHEMES:
        h = np.genfromtxt(os.path.join(RES, f"carbuncle_{s}_o1_hist.csv"), delimiter=",", names=True)
        line(a1, h["iter"], np.maximum(h["max_abs_v"], 1e-17), s)
    a1.set_yscale("log")
    a1.set_xlabel("Iteration")
    a1.set_ylabel(r"max $|v|$")
    a1.set_title("Steady M = 20 normal shock, 25 × 25, 1e-6 noise", loc="left")
    a1.legend(loc="center right")
    a2 = fig.add_subplot(sub[1])
    d, m = load("carbuncle", "roe")
    x, y = grid(m)
    a2.plot(np.arange(m["ny"]), d[:, m["nx"] // 2 + 2, 0], color=COLOR["roe"], marker="o", ms=4, lw=1.2,
            label="Roe")
    d2, _ = load("carbuncle", "vl")
    a2.plot(np.arange(m["ny"]), d2[:, m["nx"] // 2 + 2, 0], color=COLOR["vl"], ls=STYLE["vl"], marker="s", ms=4,
            lw=1.2, label="Van Leer")
    a2.set_xlabel("row index j")
    a2.set_ylabel(r"$\rho$, 2 cells behind shock")
    a2.set_title("Odd–even decoupling left in the Roe solution", loc="left")
    a2.legend(loc="best")
    fig.suptitle("Shock instability: Quirk's Mach-6 channel shock (density contours, 800 × 20, t = 4) "
                 "and a perturbed steady shock", x=0.01, ha="left", fontsize=12, y=0.98)
    fig.savefig(os.path.join(FIG, "fig9_shock_instability.png"))
    plt.close(fig)


if __name__ == "__main__":
    g = 1.4
    riemann_figure("contact", (1.4, 0.0, 1.0), (1.0, 0.0, 1.0), 1e-9,
                   "Test case 1 in 2-D — stationary contact discontinuity (t = 1.0)", "fig1_contact.png")
    M = 2.0
    p1 = 1 / (g * M * M)
    r2 = (g + 1) * M * M / ((g - 1) * M * M + 2)
    p2 = p1 * (1 + 2 * g / (g + 1) * (M * M - 1))
    riemann_figure("shock", (1.0, 1.0, p1), (r2, 1 / r2, p2), 1e-9,
                   "Test case 2 in 2-D — stationary M = 2 normal shock (t = 2.0)", "fig2_normal_shock.png")
    riemann_figure("sod", (1.0, 0.75, 1.0), (0.125, 0.0, 0.1), 0.2,
                   "Test case 3 in 2-D — modified Sod shock tube (t = 0.2)", "fig3_sod.png")
    sod_order_figure()
    oblique_figure()
    explosion_figures()
    riemann3_figure()
    instability_figure()
    print("figures written to", os.path.abspath(FIG))
