"""Slide-sized figures (one idea per figure) for the Beamer deck → slides/figures/."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import plot_all as P  # noqa: E402
from references import exact_riemann, oblique_exact_line, oblique_states, radial_reference  # noqa: E402

OUT = os.path.join(P.ROOT, "slides", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "lines.linewidth": 1.2,
                     "grid.linewidth": 0.4, "axes.linewidth": 0.6})
W = 4.6  # inches ≈ Beamer \textwidth at 4:3
SCH, LAB, COL, STY = P.SCHEMES, P.LABEL, P.COLOR, P.STYLE
EX = {**P.EXACT, "lw": 1.0}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def exact_line(L, R, t):
    xe = np.linspace(0, 1, 2001)
    return xe, exact_riemann(L, R, xe, t)


def riemann_slides(base, L, R, t, tag):
    xe, ex = exact_line(L, R, t)
    # density: aligned vs rotated
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for ax, suf, ttl in zip(axes, ["_x", "_diag"], ["Grid-aligned (100 cells)", r"Rotated $45^\circ$ (100$\times$100)"]):
        ax.plot(xe, ex[0], zorder=0, **EX)
        for s in SCH:
            x, r, _, _ = P.profile(base + suf, s)
            ax.plot(x, r, color=COL[s], ls=STY[s], label=LAB[s])
        ax.set_title(ttl, loc="left")
        ax.set_xlabel(r"$x$" if suf == "_x" else r"$0.5+(x+y-1)/\sqrt{2}$")
    axes[0].set_ylabel(r"Density $\rho$")
    axes[1].legend(loc="best", handlelength=2.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, f"{tag}_density")
    # velocity and pressure, rotated case
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35))
    for c, (q, lab) in enumerate([(1, r"Normal velocity $u_n$"), (2, r"Pressure $p$")]):
        ax = axes[c]
        ax.plot(xe, ex[q], zorder=0, **EX)
        for s in SCH:
            prof = P.profile(base + "_diag", s)
            ax.plot(prof[0], prof[q + 1], color=COL[s], ls=STY[s], label=LAB[s])
        ax.set_ylabel(lab)
        ax.set_xlabel(r"$0.5+(x+y-1)/\sqrt{2}$")
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[1].legend(loc="best", handlelength=2.4)
    fig.tight_layout(w_pad=0.8)
    save(fig, f"{tag}_vel_pres")


def sod_order():
    xe, ex = exact_line((1.0, 0.75, 1.0), (0.125, 0.0, 0.1), 0.2)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for ax, o in zip(axes, [1, 2]):
        ax.plot(xe, ex[0], zorder=0, **EX)
        for s in SCH:
            x, r, _, _ = P.profile("sod_diag", s, o)
            ax.plot(x, r, color=COL[s], ls=STY[s], label=LAB[s])
        ax.set_title("First order" if o == 1 else "Second order (MUSCL + SSP-RK2)", loc="left")
        ax.set_xlabel(r"$0.5+(x+y-1)/\sqrt{2}$")
        if o == 2:
            ins = ax.inset_axes([0.08, 0.08, 0.36, 0.36])
            ins.plot(xe, ex[0], **EX)
            for s in SCH:
                x, r, _, _ = P.profile("sod_diag", s, o)
                ins.plot(x, r, color=COL[s], ls=STY[s])
            ins.set_xlim(0.74, 0.82)
            ins.set_ylim(0.3, 0.62)
            ins.tick_params(labelsize=5)
            ins.set_title("contact", fontsize=6, pad=1)
    axes[0].set_ylabel(r"Density $\rho$")
    axes[1].legend(loc="upper right", handlelength=2.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "sod_order")


def oblique():
    s1, s2, s3, b1, br, xw = oblique_states()
    levels = np.linspace(0.65, 3.0, 25)
    fig, axes = plt.subplots(2, 1, figsize=(W, 2.55))
    for ax, s in zip(axes, ["sw", "roe"]):
        d, m = P.load("oblique", s)
        x, y = P.grid(m)
        cf = ax.contourf(x, y, d[:, :, 3], levels=levels, cmap=P.SEQ, extend="both")
        ax.contour(x, y, d[:, :, 3], levels=levels[::2], colors=P.INK, linewidths=0.25)
        ax.plot([xw - 1 / np.tan(b1), xw], [1, 0], color="w", lw=0.7, ls=(0, (2, 2)))
        ax.plot([xw, xw + 1 / np.tan(br)], [0, 1], color="w", lw=0.7, ls=(0, (2, 2)))
        ax.set_aspect("equal")
        ax.set_xlim(0, 4)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{LAB[s]}: pressure", loc="left", pad=2)
        ax.set_yticks([0, 1])
    axes[0].set_xticklabels([])
    axes[1].set_xlabel("x", labelpad=1)
    cb = fig.colorbar(cf, ax=axes, shrink=0.9, pad=0.02, ticks=[0.75, 1.5, 2.25, 3.0])
    cb.ax.tick_params(labelsize=6)
    save(fig, "oblique_fields")

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3))
    xe = np.linspace(0, 4, 4001)
    _, pe = oblique_exact_line(xe, 0.5)
    axes[0].plot(xe, pe, zorder=0, **EX)
    for s in SCH:
        d, m = P.load("oblique", s)
        x, y = P.grid(m)
        j = np.searchsorted(y, 0.5)
        axes[0].plot(x, 0.5 * (d[j - 1, :, 3] + d[j, :, 3]), color=COL[s], ls=STY[s], label=LAB[s])
        h = np.genfromtxt(os.path.join(P.RES, f"oblique_{s}_o1_hist.csv"), delimiter=",", names=True)
        axes[1].plot(h["iter"], h["rel_residual"], color=COL[s], ls=STY[s], label=LAB[s])
    axes[0].set_xlabel("x")
    axes[0].set_ylabel(r"$p$ on $y=0.5$")
    axes[0].legend(loc="upper left", handlelength=2.4)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel(r"$\|R_\rho\|_2/\|R_\rho^{(1)}\|_2$")
    fig.tight_layout(w_pad=0.8)
    save(fig, "oblique_lines")


def explosion():
    rc, rr, _, pr = radial_reference(n=4000)
    levels = np.linspace(0.08, 1.05, 30)
    fig, axes = plt.subplots(2, 4, figsize=(W, 2.75), gridspec_kw=dict(height_ratios=[1, 0.9]))
    for k, s in enumerate(SCH):
        d, m = P.load("explosion", s, 2)
        x, y = P.grid(m)
        ax = axes[0, k]
        ax.contourf(x, y, d[:, :, 0], levels=levels, cmap=P.SEQ, extend="both")
        ax.contour(x, y, d[:, :, 0], levels=levels[::2], colors=P.INK, linewidths=0.2)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(LAB[s], fontsize=7, pad=2)
        X, Y = np.meshgrid(x, y)
        a = axes[1, k]
        a.scatter(np.hypot(X, Y).ravel(), d[:, :, 0].ravel(), s=0.25, color=COL[s], alpha=0.3,
                  linewidths=0, rasterized=True)
        a.plot(rc, rr, **{**EX, "lw": 0.8})
        a.set_xlim(0, 1)
        a.set_xlabel("r", labelpad=1)
        if k:
            a.set_yticklabels([])
    axes[1, 0].set_ylabel(r"$\rho$")
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    save(fig, "explosion_fields")

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for ax, o in zip(axes, [1, 2]):
        ax.plot(rc, rr, zorder=0, **{**EX, "label": "1-D radial ref."})
        for s in SCH:
            d, m = P.load("explosion", s, o)
            x, y = P.grid(m)
            j = m["ny"] // 2
            sel = x > 0
            ax.plot(x[sel], 0.5 * (d[j - 1, sel, 0] + d[j, sel, 0]), color=COL[s], ls=STY[s], label=LAB[s])
        ax.set_xlim(0, 1)
        ax.set_xlabel(r"$r$ (cut along $y=0$)")
        ax.set_title("First order" if o == 1 else "Second order", loc="left")
    axes[0].set_ylabel(r"Density $\rho$")
    axes[1].legend(loc="upper right", handlelength=2.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "explosion_cuts")


def riemann3():
    levels = np.linspace(0.1, 1.85, 32)
    fig, axes = plt.subplots(2, 4, figsize=(W, 2.6))
    for r, o in enumerate([1, 2]):
        for k, s in enumerate(SCH):
            d, m = P.load("riemann3", s, o)
            x, y = P.grid(m)
            ax = axes[r, k]
            ax.contourf(x, y, d[:, :, 0], levels=levels, cmap=P.SEQ, extend="both")
            ax.contour(x, y, d[:, :, 0], levels=levels, colors=P.INK, linewidths=0.15)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(LAB[s], fontsize=7, pad=2)
        axes[r, 0].set_ylabel("1st order" if o == 1 else "2nd order", fontsize=7)
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    save(fig, "riemann3")


def instability():
    levels = np.linspace(0.9, 7.6, 40)
    fig, axes = plt.subplots(4, 1, figsize=(W, 2.7), sharex=True)
    for ax, s in zip(axes, SCH):
        d, m = P.load("quirk", s)
        x, y = P.grid(m)
        sel = (x > 18) & (x < 30)
        ax.contourf(x[sel], y, d[:, sel, 0], levels=levels, cmap=P.SEQ, extend="both")
        ax.contour(x[sel], y, d[:, sel, 0], levels=levels[::2], colors=P.INK, linewidths=0.2)
        ax.grid(False)
        ax.set_yticks([])
        ax.set_ylabel(LAB[s], rotation=0, ha="right", va="center", fontsize=7)
    axes[-1].set_xlabel("x", labelpad=1)
    fig.tight_layout(h_pad=0.3)
    save(fig, "quirk")

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3))
    for s in SCH:
        h = np.genfromtxt(os.path.join(P.RES, f"carbuncle_{s}_o1_hist.csv"), delimiter=",", names=True)
        axes[0].plot(h["iter"], np.maximum(h["max_abs_v"], 1e-17), color=COL[s], ls=STY[s], label=LAB[s])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel(r"max $|v|$")
    axes[0].legend(loc="center right", handlelength=2.4)
    d, m = P.load("carbuncle", "roe")
    d2, _ = P.load("carbuncle", "vl")
    jj = np.arange(m["ny"])
    axes[1].plot(jj, d[:, m["nx"] // 2 + 2, 0], color=COL["roe"], marker="o", ms=2.5, lw=0.9, label="Roe")
    axes[1].plot(jj, d2[:, m["nx"] // 2 + 2, 0], color=COL["vl"], ls=STY["vl"], marker="s", ms=2.5, lw=0.9,
                 label="Van Leer")
    axes[1].set_xlabel("row index $j$")
    axes[1].set_ylabel(r"$\rho$, 2 cells behind shock")
    axes[1].legend(loc="upper center", ncol=2)
    fig.tight_layout(w_pad=0.8)
    save(fig, "carbuncle")


if __name__ == "__main__":
    g = 1.4
    riemann_slides("contact", (1.4, 0.0, 1.0), (1.0, 0.0, 1.0), 1e-9, "contact")
    M = 2.0
    p1 = 1 / (g * M * M)
    r2 = (g + 1) * M * M / ((g - 1) * M * M + 2)
    riemann_slides("shock", (1.0, 1.0, p1), (r2, 1 / r2, p1 * (1 + 2 * g / (g + 1) * (M * M - 1))), 1e-9, "shock")
    riemann_slides("sod", (1.0, 0.75, 1.0), (0.125, 0.0, 0.1), 0.2, "sod")
    sod_order()
    oblique()
    explosion()
    riemann3()
    instability()
    print("slide figures →", OUT)
