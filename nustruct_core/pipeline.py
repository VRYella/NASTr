"""One-call analysis of a PDB file with the three approaches."""
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

from .detect import detect
from .multiplex import find_multiplexes
from . import x3dna, nuparm, curves, compare, native
from .frames import export_helix_frames


@dataclass
class HelixResult:
    helix: object
    results: dict
    steps: pd.DataFrame
    bp: pd.DataFrame
    helical: pd.DataFrame
    grooves: pd.DataFrame
    step_stats: pd.DataFrame
    bp_stats: pd.DataFrame
    helical_stats: pd.DataFrame
    groove_stats: pd.DataFrame
    summary: str
    backbone: list = field(default_factory=list)
    axis: pd.DataFrame = None
    native: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    frame_tables: dict = field(default_factory=dict)


@dataclass
class MultiplexResult:
    multiplex: object
    curves: dict
    summary: str
    native: dict = field(default_factory=dict)


def _setup_library(curves_lib):
    """Use a Curves+ base library when available (argument, environment, common folders)."""
    path = curves_lib or curves.find_curves_library()
    if path:
        try:
            curves.load_curves_library(path)
        except Exception as e:                      # noqa: BLE001
            return f"Curves+ library not used ({e})"
    return curves.library_source()


def analyze_helix(helix, curves_fit=True, run_native=False, native_kw=None):
    notes = []
    res = {"3DNA": x3dna.analyze(helix), "Curves+": curves.analyze(helix, fit=curves_fit)}
    if helix.parallel:
        notes.append("Parallel duplex: NUPARM (antiparallel duplexes only) and 3DNA groove widths "
                     "(antiparallel only) are not applicable.")
        res["3DNA"].pop("groove", None)
    else:
        res["NUPARM"] = nuparm.analyze(helix)
    notes.append("Curves+ base library: " + curves.library_source())
    steps, bp = compare.merged_steps(res), compare.merged_bp(res)
    hel = compare.merged_helical(res)
    gro = compare.merged_grooves(res)
    ss = compare.agreement_table(steps, compare.STEP_PARAMS)
    bs = compare.agreement_table(bp, list(compare.BP_SHARED), compare.BP_SHARED)
    hs = compare.helical_agreement(hel)
    gs = compare.groove_agreement(gro)
    frame_tables = export_helix_frames(helix, res)
    hr = HelixResult(helix, res, steps, bp, hel, gro, ss, bs, hs, gs,
                     compare.summary_text(ss, bs, gs, helix, hs),
                     backbone=res["Curves+"]["backbone"], axis=res["Curves+"]["axis"], notes=notes,
                     frame_tables=frame_tables)
    if run_native:
        kw = native_kw or {}
        hr.native = {"3DNA": None if helix.parallel else native.run_3dna(helix, kw.get("x3dna_root")),
                     "NUPARM": None if helix.parallel else native.run_nuparm(helix, kw.get("nuparm_exe")),
                     "Curves+": native.run_curves(helix, kw.get("curves_exe"), kw.get("curves_lib"))}
    return hr


def analyze_multiplex(mx, curves_fit=True, run_native=False, native_kw=None):
    res = curves.analyze(mx, fit=curves_fit)
    g = res["groove"]
    lines = [mx.describe(), "Only Curves+ treats three- and four-stranded structures; 3DNA and NUPARM "
             "analyse the Watson-Crick duplex part (reported separately when detected).",
             "Curves+ base library: " + curves.library_source()]
    st = res["step"]
    lines.append("Mean step parameters: " + ", ".join(
        f"{c} {st[c].mean():.2f}" for c in ["Shift", "Slide", "Rise", "Tilt", "Roll", "Twist", "H-Ris", "H-Twi"]))
    if len(g):
        for c in g.columns[2:]:
            if c.startswith("W"):
                d = "D" + c[1:]
                lines.append(f"Groove {c[1:]}: mean width {g[c].mean():.2f} A, mean depth {g[d].mean():.2f} A")
    mr = MultiplexResult(mx, res, "\n".join(lines))
    if run_native:
        kw = native_kw or {}
        mr.native = {"Curves+": native.run_curves(mx, kw.get("curves_exe"), kw.get("curves_lib"))}
    return mr


def analyze_pdb(path, model=1, min_bp=4, dna_only=True, curves_fit=True, multiplexes=True,
                curves_lib=None, run_native=False, native_kw=None, multiplex_thresholds=None):
    lib = _setup_library(curves_lib)
    nts, pairs, helices = detect(path, model=model, min_bp=min_bp, dna_only=dna_only)
    mxs = []
    if multiplexes:
        mxs = [m for m in find_multiplexes(nts, thresholds=multiplex_thresholds) if not (dna_only and m.is_rna)]
    return {"file": str(path), "n_nucleotides": len(nts), "n_pairs": len(pairs), "curves_library": lib,
            "helices": [analyze_helix(h, curves_fit, run_native, native_kw) for h in helices],
            "multiplexes": [analyze_multiplex(m, curves_fit, run_native, native_kw) for m in mxs]}


def native_check(hr):
    """Python re-implementation versus native program output (max |difference|)."""
    rows = []
    nat = getattr(hr, "native", None) or {}
    spec = {"3DNA": [("step", "step"), ("bp", "bp"), ("helical", "helical"), ("groove", "groove")],
            "NUPARM": [("step", "step"), ("helical", "helical"), ("bp", "bp"), ("bl", "bl"), ("global", "global")],
            "Curves+": [("step", "step"), ("bp", "bp"), ("axis", "axis"), ("groove", "groove")]}
    for app, keys in spec.items():
        n = nat.get(app)
        res = hr.results.get(app) if hasattr(hr, "results") else None
        if not n or not res:
            continue
        for ours_key, nat_key in keys:
            a, b = res.get(ours_key), n.get(nat_key)
            if a is None or b is None or not len(a) or not len(b):
                continue
            if "level" in a.columns:
                m = a.merge(b, on="level", suffixes=("", "_native"))
            else:
                k = a.columns[0]
                m = a.merge(b, left_on=k, right_on=b.columns[0], suffixes=("", "_native"))
            for c in a.columns:
                if c + "_native" in m and pd.api.types.is_numeric_dtype(m[c]) and c not in ("step", "bp", "level"):
                    d = (m[c] - m[c + "_native"]).abs()
                    rows.append(dict(approach=app, table=ours_key, parameter=c,
                                     n=int(d.notna().sum()), max_abs_diff=d.max(), mean_abs_diff=d.mean()))
        if app == "Curves+" and "backbone" in n:
            for k, (o, nn) in enumerate(zip(res["backbone"], n["backbone"]), 1):
                m = o.merge(nn, on="level", suffixes=("", "_native"))
                for c in ["Alpha", "Beta", "Gamma", "Delta", "Epsil", "Zeta", "Chi", "Phase", "Ampli"]:
                    d = (m[c] - m[c + "_native"]).abs()
                    rows.append(dict(approach=app, table=f"backbone{k}", parameter=c, n=int(d.notna().sum()),
                                     max_abs_diff=d.max(), mean_abs_diff=d.mean()))
    return pd.DataFrame(rows)


def export(result, outdir):
    """Write all tables to CSV files and one Excel workbook per structure."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(result["file"]).stem
    paths = []
    for k, hr in enumerate(result["helices"], 1):
        tables = {"steps_merged": hr.steps, "bp_merged": hr.bp, "helical_merged": hr.helical,
                  "grooves_merged": hr.grooves, "stats_steps": hr.step_stats, "stats_bp": hr.bp_stats,
                  "stats_helical": hr.helical_stats, "stats_grooves": hr.groove_stats,
                  "Curves_axis": hr.axis}
        tables.update(hr.frame_tables or {})
        for app, r in hr.results.items():
            for name, df in r.items():
                if isinstance(df, pd.DataFrame) and len(df):
                    tables[f"{app.replace('+', '')}_{name}"] = df
        for si, bb in enumerate(hr.backbone, 1):
            tables[f"backbone_strand{si}"] = bb
        _write(outdir, f"{stem}_helix{k}", tables, hr.summary, paths)
    for k, mr in enumerate(result.get("multiplexes", []), 1):
        tables = {f"Curves_{n}": d for n, d in mr.curves.items() if isinstance(d, pd.DataFrame) and len(d)}
        bp = mr.curves["bp"]
        if isinstance(bp, list):
            for i, d in enumerate(bp, 2):
                tables[f"Curves_intra_strand1-{i}"] = d
            tables.pop("Curves_bp", None)
        for si, bb in enumerate(mr.curves["backbone"], 1):
            tables[f"backbone_strand{si}"] = bb
        _write(outdir, f"{stem}_multiplex{k}", tables, mr.summary, paths)
    return paths


def _write(outdir, prefix, tables, summary, paths):
    xl = outdir / f"{prefix}.xlsx"
    try:
        with pd.ExcelWriter(xl) as w:
            for name, df in tables.items():
                df.to_excel(w, sheet_name=name[:31], index=False)
        paths.append(xl)
    except Exception:                               # noqa: BLE001
        pass
    for name, df in tables.items():
        df.to_csv(outdir / f"{prefix}_{name}.csv", index=False)
    (outdir / f"{prefix}_summary.txt").write_text(summary + "\n")
