"""Merging of the three approaches and comparative statistics.

All functions work with the approaches that are available for a structure:
NUPARM is not applicable to parallel duplexes, and only Curves+ treats
three- and four-stranded structures.
"""
import numpy as np
import pandas as pd

APPROACHES = ["3DNA", "NUPARM", "Curves+"]
STEP_PARAMS = ["Shift", "Slide", "Rise", "Tilt", "Roll", "Twist"]
BP_SHARED = {"Buckle": ["3DNA", "NUPARM", "Curves+"],
             "Propeller": ["3DNA", "NUPARM", "Curves+"],
             "Opening": ["3DNA", "Curves+"],
             "Shear": ["3DNA", "Curves+"],
             "Stretch": ["3DNA", "Curves+"],
             "Stagger": ["3DNA", "Curves+"]}
# local helical parameters, with the name each approach uses
HEL_MAP = {"h-Rise": {"3DNA": "h-Rise", "NUPARM": "dz", "Curves+": "H-Ris"},
           "h-Twist": {"3DNA": "h-Twist", "NUPARM": "H-Twist", "Curves+": "H-Twi"},
           "Inclination": {"3DNA": "Incl", "NUPARM": "Inclination"},
           "Tip": {"3DNA": "Tip", "NUPARM": "Tip"},
           "X-disp": {"3DNA": "X-disp", "NUPARM": "dx"},
           "Y-disp": {"3DNA": "Y-disp", "NUPARM": "dy"}}
HEL_TABLE = {"3DNA": "helical", "NUPARM": "helical", "Curves+": "step"}


def available(res):
    return [a for a in APPROACHES if a in res and res[a] is not None]


def merged_steps(res):
    apps = available(res)
    base = res[apps[0]]["step"][["step", "name"]].copy()
    for p in STEP_PARAMS:
        for a in apps:
            base[f"{p}|{a}"] = res[a]["step"][p].values
    return base


def merged_bp(res):
    apps = available(res)
    bp0 = res[apps[0]]["bp"]
    base = bp0[["bp", "pair"]].copy()
    for p, pa in BP_SHARED.items():
        for a in pa:
            if a in apps:
                base[f"{p}|{a}"] = res[a]["bp"][p].values
    return base


def merged_helical(res):
    apps = available(res)
    base = res[apps[0]]["step"][["step", "name"]].copy()
    for p, names in HEL_MAP.items():
        for a, col in names.items():
            if a in apps and col in res[a][HEL_TABLE[a]]:
                base[f"{p}|{a}"] = res[a][HEL_TABLE[a]][col].values
    return base


def merged_grooves(res, wvdw=5.8):
    """Align 3DNA step-based widths with Curves+ half-integer levels (3DNA step
    i = Curves+ level i + 0.5). 3DNA widths are shown raw and corrected by the
    5.8 A phosphate van der Waals term, to be comparable with Curves+."""
    gc = res["Curves+"]["groove"]
    if "3DNA" not in res or res["3DNA"] is None or "groove" not in res["3DNA"]:
        return gc.rename(columns={"W12": "Curves+ minor W", "D12": "Curves+ minor D",
                                  "W21": "Curves+ major W", "D21": "Curves+ major D"})
    g3 = res["3DNA"]["groove"].copy()
    g3["level"] = g3["step"] + 0.5
    out = g3[["level", "name", "minor_PP", "minor_refined", "major_PP", "major_refined"]].copy()
    for c in ["minor_PP", "minor_refined", "major_PP", "major_refined"]:
        out[c + "-5.8"] = out[c] - wvdw
    if len(gc):
        out = out.merge(gc[["level", "W12", "D12", "W21", "D21"]], on="level", how="left")
        out = out.rename(columns={"W12": "Curves+ minor W", "D12": "Curves+ minor D",
                                  "W21": "Curves+ major W", "D21": "Curves+ major D"})
    return out


def pair_stats(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 2:
        return dict(n=len(x), bias=np.nan, MAD=np.nan, RMSD=np.nan, max_abs=np.nan, r=np.nan)
    d = y - x
    r = np.corrcoef(x, y)[0, 1] if np.std(x) > 0 and np.std(y) > 0 else np.nan
    return dict(n=len(x), bias=d.mean(), MAD=np.abs(d).mean(), RMSD=np.sqrt((d ** 2).mean()),
                max_abs=np.abs(d).max(), r=r)


def agreement_table(merged, params, apps_map=None):
    rows = []
    for p in params:
        apps = [a for a in (apps_map[p] if apps_map else APPROACHES) if f"{p}|{a}" in merged]
        for i in range(len(apps)):
            for j in range(i + 1, len(apps)):
                a, b = apps[i], apps[j]
                s = pair_stats(merged[f"{p}|{a}"].values, merged[f"{p}|{b}"].values)
                rows.append(dict(parameter=p, comparison=f"{b} - {a}", **s))
    return pd.DataFrame(rows)


def helical_agreement(merged):
    return agreement_table(merged, list(HEL_MAP), {p: list(v) for p, v in HEL_MAP.items()})


def groove_agreement(g):
    rows = []
    if "Curves+ minor W" not in g or "minor_PP-5.8" not in g:
        return pd.DataFrame()
    for groove in ("minor", "major"):
        for kind in ("PP", "refined"):
            s = pair_stats(g[f"{groove}_{kind}-5.8"].values, g[f"Curves+ {groove} W"].values)
            rows.append(dict(groove=groove, comparison=f"Curves+ W - 3DNA {kind} (-5.8 A)", **s))
    return pd.DataFrame(rows)


def summary_text(step_stats, bp_stats, groove_stats, helix, hel_stats=None):
    """Short, cautious textual summary of the agreement between approaches."""
    lines = [f"Structure: {helix.describe()}"]
    if len(step_stats):
        worst = step_stats.sort_values("MAD", ascending=False).iloc[0]
        best = step_stats.sort_values("MAD").iloc[0]
        lines.append(
            f"Step parameters: the largest mean absolute difference was observed for "
            f"{worst.parameter} ({worst.comparison}: MAD {worst.MAD:.2f}, bias {worst.bias:+.2f}, "
            f"r = {worst.r:.2f}); the closest agreement was observed for {best.parameter} "
            f"({best.comparison}: MAD {best.MAD:.2f}).")
        tw = step_stats[step_stats.parameter == "Twist"]
        if len(tw):
            lines.append("Twist: " + "; ".join(
                f"{r.comparison} bias {r.bias:+.2f} deg (r = {r.r:.2f})" for r in tw.itertuples()) + ".")
    if hel_stats is not None and len(hel_stats):
        ht = hel_stats[hel_stats.parameter == "h-Twist"]
        if len(ht):
            lines.append("Helical twist: " + "; ".join(
                f"{r.comparison} bias {r.bias:+.2f} deg (r = {r.r:.2f})" for r in ht.itertuples()) + ".")
    if len(bp_stats):
        pr = bp_stats[bp_stats.parameter == "Propeller"]
        if len(pr):
            lines.append("Propeller: " + "; ".join(
                f"{r.comparison} MAD {r.MAD:.2f} deg (r = {r.r:.2f})" for r in pr.itertuples()) + ".")
    if groove_stats is not None and len(groove_stats):
        for r in groove_stats.itertuples():
            if np.isfinite(r.MAD):
                lines.append(f"{r.groove.capitalize()} groove width, {r.comparison}: "
                             f"n = {r.n}, bias {r.bias:+.2f} A, MAD {r.MAD:.2f} A, r = {r.r:.2f}.")
    if groove_stats is not None and len(groove_stats) and (groove_stats["bias"].abs() > 1.5).any():
        lines.append("Caution: 3DNA computes groove widths from phosphate pairs chosen with fixed index offsets "
                     "(designed for regular right-handed duplexes), whereas Curves+ measures the minimum distance "
                     "between backbone splines. The two definitions agree for B-DNA but can differ markedly for A-form, "
                     "left-handed or strongly bent helices; interpret such differences as a difference in definition, "
                     "not as evidence for either value.")
    lines.append("Differences in translational parameters (Shift, Slide) and in Roll/Tilt mainly "
                 "reflect the different base-pair reference frames (standard least-squares frame "
                 "in 3DNA, Tsukuba frame from fitted C1'/N/C atoms in Curves+, C6-C8 line and "
                 "mean ring normal in NUPARM) rather than structural differences.")
    return "\n".join(lines)
