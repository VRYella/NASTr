"""Matplotlib figures for the comparative analysis."""
import numpy as np
import matplotlib.pyplot as plt

from .compare import STEP_PARAMS, APPROACHES

COLORS = {"3DNA": "#1f77b4", "NUPARM": "#d62728", "Curves+": "#2ca02c"}
UNITS = {"Shift": "Å", "Slide": "Å", "Rise": "Å", "Tilt": "°", "Roll": "°", "Twist": "°",
         "Shear": "Å", "Stretch": "Å", "Stagger": "Å", "Buckle": "°", "Propeller": "°", "Opening": "°"}


def _labels(names, every):
    return [n if k % every == 0 else "" for k, n in enumerate(names)]


def step_profiles(hr, figsize=(14, 7)):
    df = hr.steps
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True)
    x = df["step"].values
    for ax, p in zip(axes.ravel(), STEP_PARAMS):
        for a in APPROACHES:
            ax.plot(x, df[f"{p}|{a}"], "-o", ms=3, lw=1.2, color=COLORS[a], label=a)
        ax.set_title(f"{p} ({UNITS[p]})")
        ax.grid(alpha=0.3)
    every = max(1, len(x) // 20)
    for ax in axes[1]:
        ax.set_xticks(x)
        ax.set_xticklabels(_labels(df["name"].tolist(), every), rotation=90, fontsize=7)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Base-pair step parameters: 3DNA vs NUPARM vs Curves+")
    fig.tight_layout()
    return fig


def bp_profiles(hr, params=("Propeller", "Buckle", "Opening"), figsize=(14, 3.8)):
    df = hr.bp
    fig, axes = plt.subplots(1, len(params), figsize=figsize, sharex=True)
    x = df["bp"].values
    for ax, p in zip(np.atleast_1d(axes), params):
        for a in APPROACHES:
            c = f"{p}|{a}"
            if c in df:
                ax.plot(x, df[c], "-o", ms=3, lw=1.2, color=COLORS[a], label=a)
        ax.set_title(f"{p} ({UNITS[p]})")
        ax.set_xlabel("base pair")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.tight_layout()
    return fig


def groove_profiles(hr, figsize=(14, 7)):
    g = hr.grooves
    gc = hr.results["Curves+"]["groove"]
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    for col, groove, cw, cd in ((0, "minor", "W12", "D12"), (1, "major", "W21", "D21")):
        ax = axes[0, col]
        ax.plot(g["level"], g[f"{groove}_PP-5.8"], "s--", ms=4, color=COLORS["3DNA"],
                alpha=0.6, label="3DNA P-P (−5.8 Å)")
        ax.plot(g["level"], g[f"{groove}_refined-5.8"], "s-", ms=4, color=COLORS["3DNA"],
                label="3DNA refined (−5.8 Å)")
        if len(gc):
            ax.plot(gc["level"], gc[cw], "o-", ms=3, color=COLORS["Curves+"], label="Curves+ width")
        ax.set_title(f"{groove.capitalize()} groove width (Å)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        ax = axes[1, col]
        if len(gc):
            ax.plot(gc["level"], gc[cd], "o-", ms=3, color=COLORS["Curves+"], label="Curves+ depth")
        ax.set_title(f"{groove.capitalize()} groove depth (Å) — Curves+ only")
        ax.set_xlabel("level (base pair; .5 = between pairs)")
        ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, "NUPARM does not define groove width or depth; 3DNA defines width only.",
             ha="center", fontsize=8, style="italic")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig


def agreement_heatmap(stats, value="MAD", title="Mean absolute difference between approaches"):
    piv = stats.pivot(index="parameter", columns="comparison", values=value)
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * piv.shape[1], 0.6 + 0.45 * piv.shape[0]))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < np.nanmax(piv.values) * 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def pairwise_scatter(hr, params=("Twist", "Roll", "Slide"), figsize=(13, 4)):
    df = hr.steps
    fig, axes = plt.subplots(1, len(params), figsize=figsize)
    pairs = [("3DNA", "NUPARM"), ("3DNA", "Curves+"), ("NUPARM", "Curves+")]
    marks = ["o", "s", "^"]
    for ax, p in zip(np.atleast_1d(axes), params):
        allv = []
        for (a, b), m in zip(pairs, marks):
            x, y = df[f"{p}|{a}"], df[f"{p}|{b}"]
            ax.scatter(x, y, s=14, marker=m, alpha=0.7, label=f"{b} vs {a}")
            allv += list(x) + list(y)
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        ax.plot([lo, hi], [lo, hi], "k:", lw=1)
        ax.set_title(f"{p} ({UNITS[p]})")
        ax.set_xlabel("first approach")
        ax.set_ylabel("second approach")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def helical_profiles(hr, figsize=(14, 7)):
    """Local helical parameters: 3DNA, NUPARM, Curves+ (H-Ris, H-Twi only)."""
    from .compare import HEL_MAP
    df = hr.helical
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True)
    x = df["step"].values
    for ax, p in zip(axes.ravel(), HEL_MAP):
        for a in APPROACHES:
            c = f"{p}|{a}"
            if c in df:
                ax.plot(x, df[c], "-o", ms=3, lw=1.2, color=COLORS[a], label=a)
        ax.set_title(p)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("step")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Local helical parameters (Curves+ defines h-Rise and h-Twist; its axis-based "
                 "Xdisp/Ydisp/Inclin/Tip are per level, see axis_profiles)", fontsize=10)
    fig.tight_layout()
    return fig


def axis_profiles(hr, figsize=(14, 3.8)):
    """Curves+ curvilinear-axis parameters per level."""
    ax_df = hr.axis
    fig, axes = plt.subplots(1, 5, figsize=figsize, sharex=True)
    for ax, c in zip(axes, ["Xdisp", "Ydisp", "Inclin", "Tip", "Ax-bend"]):
        ax.plot(ax_df["level"], ax_df[c], "-o", ms=3, color=COLORS["Curves+"])
        ax.set_title(c)
        ax.set_xlabel("level")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def backbone_profiles(backbone, figsize=(14, 6)):
    """Backbone torsions and sugar pucker phase for each strand (Curves+ definitions)."""
    cols = ["Alpha", "Beta", "Gamma", "Delta", "Epsil", "Zeta", "Chi", "Phase"]
    fig, axes = plt.subplots(2, 4, figsize=figsize, sharex=True)
    for ax, c in zip(axes.ravel(), cols):
        for k, df in enumerate(backbone, 1):
            ax.plot(df["level"], df[c], "-o", ms=3, lw=1, label=f"strand {k}")
        ax.set_title(c + " (°)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def multiplex_grooves(mr, figsize=(13, 5)):
    """Groove widths and depths between adjacent strands of a triplex/quadruplex."""
    g = mr.curves["groove"]
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)
    for c in g.columns[2:]:
        ax = axes[0] if c.startswith("W") else axes[1]
        ax.plot(g["level"], g[c], "-o", ms=3, label=c[1:3] if len(c) > 2 else c)
    axes[0].set_title("Groove width (Å) between adjacent strands")
    axes[1].set_title("Groove depth (Å)")
    for ax in axes:
        ax.set_xlabel("level")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, title="strands", fontsize=8)
    fig.tight_layout()
    return fig
