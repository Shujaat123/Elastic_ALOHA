"""Regenerate Figures 1 through 8 from one completed experiment."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes
import numpy as np
import pandas as pd
import aloha_direct3d_study as d3

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["iter42"])
mode = parser.parse_args().mode
ROOT = Path(__file__).resolve().parents[1] / "results" / mode
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"pdf.fonttype": 42, "image.interpolation": "nearest"})


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(
            OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06
        )


# Fig 1. Draw the schematic independently of the data.
fig, ax = plt.subplots(figsize=(13, 1.95))
ax.set(xlim=(0, 12), ylim=(0, 2))
ax.axis("off")
for start, end, name, col in [
    (0, 4, "Data model", "#e3f2fa"),
    (4, 10, "ALOHA reconstruction", "#e2f4f0"),
    (10, 12, "Output", "#eeeaf9"),
]:
    ax.add_patch(
        FancyBboxPatch(
            (start + 0.05, 0.06),
            end - start - 0.10,
            1.88,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor=col,
            edgecolor="none",
        )
    )
    ax.text(
        (start + end) / 2,
        1.64,
        name,
        ha="center",
        va="center",
        weight="bold",
        fontsize=12,
        color="#18334b",
    )
labels = [
    "Sparse P/S data\n" + r"$\mathbf{U}_p,\ \mathbf{U}_s$",
    "Fourier recovery\n" + r"$(\mathbf{U}_p+\mathbf{U}_s)/a^3$",
    "Enforce conjugate\nsymmetry",
    "3-D Hankel lift\n" + r"$\mathcal{H}_p(X_c)$",
    "Low-rank fit\n" + r"$UV^{H}$",
    "Inverse synthesis\n" + r"$\mathbf{J}_N(\mathbf{x})$",
]
for i, label in enumerate(labels):
    ax.add_patch(
        FancyBboxPatch(
            (2 * i + 0.17, 0.22),
            1.66,
            1.09,
            boxstyle="round,pad=.02,rounding_size=.06",
            facecolor="white",
            edgecolor="#7490a4",
        )
    )
    ax.text(
        2 * i + 1, 0.76, label, ha="center", va="center", fontsize=10.5, linespacing=1.5
    )
    if i:
        ax.annotate(
            "",
            (2 * i + 0.16, 0.76),
            (2 * i - 0.16, 0.76),
            arrowprops=dict(
                arrowstyle="-|>", color="#253d50", lw=1.35, shrinkA=0, shrinkB=0
            ),
        )
save(fig, "fig1_workflow")
plt.close(fig)
NPZ = ROOT / "representative_40pct_recons.npz"
d = np.load(NPZ)
J = d["J"]
Jband = d["Jband"]
mask = d["mask"]
x = d["x"]
recs = {
    "Zero-fill": d["zero"],
    "L1-CS": d["l1"],
    "TV-CS": d["tv"],
    "L1-TV-CS": d["l1tv"],
    "ALOHA": d["aloha"],
}
M = J.shape[1]
c = M // 2
A = d3.LowFreqDFT(M, 10)
C = A.fwd(J)
Up, Us = d3.ps_project(C)
# Fig 2 2D-to-3D source relation
fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.4))
# top: central z=-1/82 J1,J2, J3(y=-1/82) to show 3D
planes = [J[0, :, :, c].T, J[1, :, :, c].T, J[2, :, c, :].T]
titles = ["$J_1$: $z=-1/82$", "$J_2$: $z=-1/82$", "$J_3$: $y=-1/82$"]
for j, (P, tit) in enumerate(zip(planes, titles)):
    vmax = max(abs(P.min()), abs(P.max()))
    im = axs[0, j].imshow(
        P,
        origin="lower",
        extent=[x[0] - 0.5 / M, x[-1] + 0.5 / M] * 2,
        cmap="viridis",
        vmin=-vmax,
        vmax=vmax,
    )
    axs[0, j].set_title(tit, fontsize=10)
    axs[0, j].set_xlabel("coordinate")
    axs[0, j].set_ylabel("coordinate")
    fig.colorbar(im, ax=axs[0, j], fraction=0.046, pad=0.04)
# bottom orthogonal magnitude slices
mag = np.sqrt(np.sum(J**2, axis=0))
for j, (P, tit) in enumerate(
    [
        (mag[:, :, c].T, "$|J|$: $z=-1/82$"),
        (mag[:, c, :].T, "$|J|$: $y=-1/82$"),
        (mag[c, :, :].T, "$|J|$: $x=-1/82$"),
    ]
):
    im = axs[1, j].imshow(
        P, origin="lower", extent=[x[0] - 0.5 / M, x[-1] + 0.5 / M] * 2, cmap="viridis"
    )
    axs[1, j].set_title(tit, fontsize=10)
    axs[1, j].set_xlabel("coordinate")
    axs[1, j].set_ylabel("coordinate")
    fig.colorbar(im, ax=axs[1, j], fraction=0.046, pad=0.04)
fig.suptitle(
    "Matched direct 3-D extension of the original smooth 2-D elastic vector source",
    fontsize=13,
)
fig.tight_layout()
save(fig, "fig2_source_extension")
plt.close(fig)

# Fig 3 Fourier / P/S / mask, central kz=0
vmag = lambda X: np.sqrt(np.sum(np.abs(X) ** 2, axis=0))
Cv = vmag(C)
Upv = vmag(Up)
Usv = vmag(Us)
n = C.shape[1]
cc = n // 2
fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
arrs = [
    np.log10(Cv[:, :, cc].T + 1e-8),
    np.log10(Upv[:, :, cc].T + 1e-8),
    np.log10(Usv[:, :, cc].T + 1e-8),
    mask[:, :, cc].T.astype(float),
]
titles = [
    r"$\log_{10}\|\widehat{\mathbf{J}}\|$",
    "$\\log_{10}|U_p|$",
    "$\\log_{10}|U_s|$",
    "Representative 40% mask",
]
for ax, P, tit in zip(axs, arrs, titles):
    im = ax.imshow(
        P,
        origin="lower",
        cmap="viridis",
        extent=[-10.5, 10.5] * 2,
        interpolation="nearest",
    )
    ax.set_title(tit, fontsize=10)
    ax.set_xlabel("$k_1$")
    ax.set_ylabel("$k_2$")
    if "mask" not in tit.lower():
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.suptitle(
    "Elastic P/S decomposition and sparse Fourier acquisition ($k_3=0$ plane)",
    fontsize=13,
)
fig.tight_layout()
save(fig, "fig3_fourier_ps_mask")
plt.close(fig)

# Fig 5 reconstruction grid (copy/rebuild cleaner)
allm = [("Reference", J), ("Full band", Jband)] + list(recs.items())
fig, axs = plt.subplots(3, len(allm), figsize=(15.5, 6.9))
for comp in range(3):
    # display plane chosen to expose component structure
    get = lambda V: V[comp, :, :, c].T if comp < 2 else V[comp, :, c, :].T
    refp = get(J)
    lo, hi = refp.min(), refp.max()
    for q, (name, V) in enumerate(allm):
        axs[comp, q].imshow(get(V), origin="lower", cmap="viridis", vmin=lo, vmax=hi)
        axs[comp, q].set_xticks([])
        axs[comp, q].set_yticks([])
        if comp == 0:
            axs[comp, q].set_title(name, fontsize=9)
        if q == 0:
            axs[comp, q].set_ylabel(f"$J_{comp+1}$", fontsize=11)
fig.suptitle(
    "40% sampling, 5% P/S noise     |     J1 and J2 at z = -1/82, J3 at y = -1/82",
    fontsize=13,
)
fig.tight_layout()
save(fig, "fig5_reconstruction_slices")
plt.close(fig)

# Fig 6 error maps, 3 x 4
sel = ["L1-CS", "TV-CS", "L1-TV-CS", "ALOHA"]
fig, axs = plt.subplots(3, 4, figsize=(10.5, 7.2))
for comp in range(3):
    get = lambda V: V[comp, :, :, c].T if comp < 2 else V[comp, :, c, :].T
    errs = [np.abs(get(recs[m]) - get(J)) for m in sel]
    vmax = max(e.max() for e in errs)
    for q, (m, e) in enumerate(zip(sel, errs)):
        im = axs[comp, q].imshow(e, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
        axs[comp, q].set_xticks([])
        axs[comp, q].set_yticks([])
        if comp == 0:
            axs[comp, q].set_title(m, fontsize=10)
        if q == 0:
            axs[comp, q].set_ylabel(f"$|e(J_{comp+1})|$", fontsize=10)

fig.subplots_adjust(
    top=0.90, left=0.06, right=0.89, bottom=0.02, wspace=0.08, hspace=0.12
)
for row in axs:
    pos = row[-1].get_position()
    fig.colorbar(
        row[-1].images[0], cax=fig.add_axes([pos.x1 + 0.012, pos.y0, 0.012, pos.height])
    )
fig.suptitle(
    "Absolute errors at 40% sampling     |     J1 and J2 at z = -1/82, J3 at y = -1/82",
    fontsize=13,
)
save(fig, "fig6_error_maps")
plt.close(fig)

# Fig 4 sampling curve, excluding zero fill in primary plot but show all reconstruction methods
trials = pd.read_csv(ROOT / "direct3d_trials.csv")
trials = trials[trials.Method.isin(["L1-CS", "TV-CS", "L1-TV-CS", "ALOHA"])]
agg = trials.groupby(["Sampling", "Method"]).RelL2.agg(["mean", "std"]).reset_index()
fig, ax = plt.subplots(figsize=(6.8, 4.5))
for m in ["L1-CS", "TV-CS", "L1-TV-CS", "ALOHA"]:
    z = agg[agg.Method == m]
    ax.errorbar(
        100 * z.Sampling, z["mean"], yerr=z["std"], marker="o", capsize=3, label=m
    )
ax.set_xlabel("Fourier sampling (%)")
ax.set_ylabel("Relative $L_2$ error")
ax.grid(alpha=0.25)
ax.legend(fontsize=9)
fig.tight_layout()
save(fig, "fig4_sampling_curve")
plt.close(fig)

# Fig 8 paired distributions at 40/50%: boxplot + individual points
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
for ax, rate in zip(axs, [0.4, 0.5]):
    sub = trials[trials.Sampling == rate]
    data = [
        sub[sub.Method == m].RelL2.values
        for m in ["L1-CS", "TV-CS", "L1-TV-CS", "ALOHA"]
    ]
    ax.boxplot(
        data,
        tick_labels=["$\\ell_1$-CS", "TV-CS", "$\\ell_1$-TV", "ALOHA"],
        showmeans=True,
    )
    for j, vals in enumerate(data, 1):
        xs = np.linspace(j - 0.06, j + 0.06, len(vals))
        ax.scatter(xs, vals, s=22, zorder=3)
    ax.set_title(f"{int(rate*100)}% sampling, $n=5$ masks")
    ax.grid(axis="y", alpha=0.25)
axs[0].set_ylabel("Relative $L_2$ error")
fig.suptitle("Run-to-run reconstruction variability")
fig.tight_layout()
save(fig, "fig8_statistics_boxplots")
plt.close(fig)

# Combined isosurfaces and central sample planes. Use one threshold pair and one intensity scale.
vols = [
    ("Reference", J),
    ("Zero-fill", recs["Zero-fill"]),
    ("L1-TV-CS", recs["L1-TV-CS"]),
    ("ALOHA", recs["ALOHA"]),
]
peak = vmag(J).max()

fig = plt.figure(figsize=(11, 6.15))
grid = fig.add_gridspec(
    2, 4, left=0.06, right=0.99, bottom=0.16, top=0.93, hspace=0.025, wspace=0.04
)
for i, ((name, V), color) in enumerate(
    zip(vols, ["#19628f", "#c86b28", "#29823b", "#752c96"])
):
    mag = vmag(V)
    ax = fig.add_subplot(grid[0, i], projection="3d")
    for pct, alpha in [(55, 0.98), (30, 0.29)]:
        level = pct * peak / 100
        if not mag.min() < level < mag.max():
            continue
        pts, faces, _, _ = marching_cubes(mag, level=level, spacing=(1 / M,) * 3)
        pts += x[0]
        surf = ax.plot_trisurf(
            *pts.T,
            triangles=faces,
            linewidth=0,
            antialiased=True,
            color=color,
            alpha=alpha,
        )
        surf.set_rasterized(True)
    ax.set_title(name, fontsize=12, weight="bold")
    ax.set(
        xlim=(-0.38, 0.38),
        ylim=(-0.38, 0.38),
        zlim=(-0.38, 0.38),
        xticks=[],
        yticks=[],
        zticks=[],
    )
    ax.set_box_aspect((1, 1, 1), zoom=1.1)
    ax.view_init(24, -58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
    ax = fig.add_subplot(grid[1, i])
    plane = mag[:, :, c].T
    im = ax.imshow(
        plane,
        vmin=0,
        vmax=peak,
        cmap="magma",
        origin="lower",
        extent=[x[0] - 0.5 / M, x[-1] + 0.5 / M] * 2,
        interpolation="bilinear",
    )
    for pct, style in [(0.30, "--"), (0.55, "-")]:
        if plane.min() < pct * peak < plane.max():
            ax.contour(
                x,
                x,
                plane,
                levels=[pct * peak],
                colors="white",
                linestyles=style,
                linewidths=0.85,
            )
    ax.set(xticks=[], yticks=[])
fig.text(
    0.034, 0.73, "3-D isosurfaces", rotation=90, ha="center", va="center", fontsize=11
)
fig.text(
    0.034, 0.35, "Magnitude slice", rotation=90, ha="center", va="center", fontsize=11
)
fig.colorbar(
    im,
    cax=fig.add_axes([0.21, 0.112, 0.63, 0.019]),
    orientation="horizontal",
    label=r"Vector magnitude $\|\mathbf{J}\|_2$",
)
fig.text(
    0.52,
    0.008,
    "Dashed contour and outer surface  30%     •     Solid contour and inner surface  55% of reference peak",
    ha="center",
    fontsize=9,
)
save(fig, "fig7_final_combined")
plt.close(fig)
print("Figures saved in", OUT)
