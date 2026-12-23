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
