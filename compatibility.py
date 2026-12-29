"""Legacy-oriented exports with explicit provenance and compatibility claims.

These exports preserve NASTr's native parameter names and table organization.
They are NOT byte-for-byte native 3DNA/Curves+/NUPARM files unless a separately
validated native backend is used. The manifest makes this distinction explicit.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from parameter_registry import PARAMETERS

ENGINE_TABLES = {
    "3DNA": ["bp", "step", "helical", "groove"],
    "Curves+": ["bp", "step", "axis", "groove", "backbone"],
    "NUPARM": ["bp", "step", "helical", "bl", "global", "global_axis"],
}


def _tables_for(hr, engine):
    raw = hr.results.get(engine, {})
    tables = {}
    for key in ENGINE_TABLES[engine]:
        value = raw.get(key)
        if isinstance(value, pd.DataFrame) and not value.empty:
            tables[key] = value.copy()
    if engine == "Curves+" and getattr(hr, "backbone", None):
        frames=[]
        for strand, df in enumerate(hr.backbone, 1):
            if isinstance(df, pd.DataFrame) and not df.empty:
                x=df.copy(); x.insert(0,"strand",strand); frames.append(x)
        if frames: tables["backbone"] = pd.concat(frames,ignore_index=True)
    if engine == "Curves+" and isinstance(getattr(hr,"axis",None),pd.DataFrame) and not hr.axis.empty:
        tables["axis"] = hr.axis.copy()
    return tables


def export_compatibility(result: dict, outdir: str | Path) -> list[str]:
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    manifest={"software":"NASTr","compatibility_profile":"legacy-oriented tables v1",
              "claim":"Parameter names, units and table organization are retained where mapped. Files are not claimed to be byte-identical native program outputs.",
              "engines":{},"structures":[]}
    written=[]
    stem=Path(result.get("file","structure")).stem
    for hi,hr in enumerate(result.get("helices",[]),1):
        helix_id=f"helix_{hi}"
        hmeta={"sequence_strand_1":"".join(p.i.base for p in hr.helix.pairs),
               "sequence_strand_2":"".join(p.j.base for p in hr.helix.pairs),"tables":{}}
        for engine in ENGINE_TABLES:
            if engine not in hr.results: continue
            tables=_tables_for(hr,engine)
            edir=out/engine.replace("+","plus"); edir.mkdir(exist_ok=True)
            for name,df in tables.items():
                base=f"{stem}_{helix_id}_{name}"
                csv=edir/f"{base}.csv"; tsv=edir/f"{base}.tsv"; js=edir/f"{base}.json"
                df.to_csv(csv,index=False); df.to_csv(tsv,index=False,sep="\t")
                df.to_json(js,orient="records",indent=2)
                written.extend(map(str,(csv,tsv,js)))
                hmeta["tables"].setdefault(engine,{})[name]={"rows":int(len(df)),"columns":list(df.columns),
                    "files":[str(csv.relative_to(out)),str(tsv.relative_to(out)),str(js.relative_to(out))]}
            # When native executables are configured, preserve their parsed reference tables separately.
            native_data=(getattr(hr,"native",None) or {}).get(engine)
            if isinstance(native_data,dict):
                ndir=out/"native_reference"/engine.replace("+","plus"); ndir.mkdir(parents=True,exist_ok=True)
                for name,df in native_data.items():
                    if not isinstance(df,pd.DataFrame) or df.empty: continue
                    nf=ndir/f"{stem}_{helix_id}_{name}_native.csv"; df.to_csv(nf,index=False); written.append(str(nf))
                    hmeta["tables"].setdefault(engine,{})[f"native_{name}"]={"rows":int(len(df)),"columns":list(df.columns),"file":str(nf.relative_to(out)),"source":"native executable parsed output"}
        # Native-vs-Python numeric checks are added only when native reference
        # tables were produced by locally configured executables.
        if getattr(hr,"native",None):
            try:
                from nustruct_core.pipeline import native_check
                validation=native_check(hr)
                if isinstance(validation,pd.DataFrame) and not validation.empty:
                    vpath=out/f"{stem}_{helix_id}_native_validation.csv"
                    validation.to_csv(vpath,index=False); written.append(str(vpath))
                    hmeta["native_validation_report"]=str(vpath.relative_to(out))
            except Exception as exc:
                hmeta["native_validation_warning"]=str(exc)
        manifest["structures"].append({helix_id:hmeta})
    # Registry and workbook preserve discoverability and provenance.
    from parameter_registry import registry_frame
    reg=registry_frame(); regpath=out/"NASTr_parameter_registry.csv"; reg.to_csv(regpath,index=False); written.append(str(regpath))
    xlsx=out/f"{stem}_NASTr_legacy_compatible.xlsx"
    try:
        with pd.ExcelWriter(xlsx,engine="openpyxl") as writer:
            reg.to_excel(writer,sheet_name="Parameter_registry",index=False)
            for hi,hr in enumerate(result.get("helices",[]),1):
                for engine in ENGINE_TABLES:
                    if engine not in hr.results: continue
                    for name,df in _tables_for(hr,engine).items():
                        sheet=f"H{hi}_{engine[:3]}_{name}"[:31]
                        df.to_excel(writer,sheet_name=sheet,index=False)
        written.append(str(xlsx))
    except Exception as exc:
        manifest.setdefault("warnings",[]).append(f"Excel export unavailable: {exc}")
    mpath=out/"NASTr_compatibility_manifest.json"
    mpath.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8"); written.append(str(mpath))
    return written

# ---------------------------------------------------------------------------
# External Original-Tool Parsers & Live Subprocess Runners (Studio v1.0.1)
# Supports: x3dna-v2.4 (.out / bp_step.pars), NUPARM (.PRM),
#           Curves+ (.lis), and pyCurves (--format json).
# Delegates .out / .PRM / .lis parsing to authoritative `nustruct_core.native`.
# ---------------------------------------------------------------------------
import json as _json
import os as _os
import shutil as _shutil
import subprocess as _subprocess
import tempfile as _tempfile


def detect_external_tools() -> dict[str, str | None]:
    """Checks PATH for external reference binaries."""
    return {
        "x3dna_find_pair": _shutil.which("find_pair"),
        "x3dna_analyze": _shutil.which("analyze"),
        "x3dna_dssr": _shutil.which("x3dna-dssr"),
        "pycurves": _shutil.which("pycurves"),
        "curves_plus": _shutil.which("Cur+") or _shutil.which("cur+"),
        "nuparm": _shutil.which("nuparm") or _shutil.which("nuparm.linux"),
    }


def _parse_via_tempfile(text: str, suffix: str, fn):
    fd, tmp_path = _tempfile.mkstemp(prefix="nastr_ext_", suffix=suffix)
    try:
        with _os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        return fn(tmp_path)
    finally:
        try:
            _os.unlink(tmp_path)
        except OSError:
            pass


def parse_x3dna_out(text: str) -> dict[str, pd.DataFrame]:
    """Parses X3DNA v2.4 `.out` report via `nustruct_core.native.parse_3dna_out`."""
    from nustruct_core.native import parse_3dna_out as _parse
    return _parse_via_tempfile(text, ".out", _parse)


def parse_x3dna_bp_step_pars(text: str) -> pd.DataFrame:
    """Parses X3DNA v2.4 `bp_step.pars` table into step parameter DataFrame."""
    rows = []
    started = False
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith("#") or ("Shift" in ln and "Slide" in ln and "Rise" in ln):
            started = True
            continue
        if not started and len(ln.split()) >= 13:
            started = True
        parts = ln.split()
        if len(parts) >= 13 and parts[0][0].isalpha():
            try:
                vals = [float(x) for x in parts[-6:]]
            except ValueError:
                continue
            rows.append({
                "step": len(rows) + 1, "name": parts[0],
                "Shift": vals[0], "Slide": vals[1], "Rise": vals[2],
                "Tilt": vals[3], "Roll": vals[4], "Twist": vals[5],
            })
    return pd.DataFrame(rows)


def parse_nuparm_prm(text: str) -> dict[str, pd.DataFrame]:
    """Parses NUPARM `.PRM` file (LC/HL/BP/BL/GL) via `nustruct_core.native.parse_nuparm_prm`."""
    from nustruct_core.native import parse_nuparm_prm as _parse
    return _parse_via_tempfile(text, ".prm", _parse)


def parse_curves_plus_lis(text: str) -> dict:
    """Parses Curves+ `.lis` output via `nustruct_core.native.parse_curves_lis`."""
    from nustruct_core.native import parse_curves_lis as _parse
    return _parse_via_tempfile(text, ".lis", _parse)


def parse_pycurves_json(text: str) -> dict[str, object]:
    """Loads pyCurves `--format json` output and extracts top-level keys + raw payload."""
    payload = _json.loads(text)
    keys = list(payload.keys()) if isinstance(payload, dict) else []
    return {"raw": payload, "top_keys": keys}


def run_pycurves_cli(structure_path: str, out_json_path: str, timeout_s: int = 180) -> dict[str, object]:
    exe = _shutil.which("pycurves")
    if not exe:
        raise FileNotFoundError("`pycurves` is not installed on PATH.")
    cmd = [exe, str(structure_path), "--format", "json", "--output-file", str(out_json_path)]
    _subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)
    return parse_pycurves_json(Path(out_json_path).read_text(encoding="utf-8"))
