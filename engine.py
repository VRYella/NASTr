"""NASTr analysis adapter around the initial DNAgeom computational core."""
from __future__ import annotations
import os, tempfile, urllib.request
from pathlib import Path
import pandas as pd
from nustruct_core.pipeline import analyze_pdb, export

RCSB_CIF = "https://files.rcsb.org/download/{pdb_id}.cif"
RCSB_PDB = "https://files.rcsb.org/download/{pdb_id}.pdb"

def fetch_pdb(pdb_id: str, fmt: str = "cif") -> tuple[str, str]:
    pdb_id = pdb_id.strip().upper()
    if len(pdb_id) != 4 or not pdb_id.isalnum(): raise ValueError("Enter a valid four-character PDB identifier.")
    ext = "cif" if fmt.lower() in {"cif", "mmcif"} else "pdb"
    url = (RCSB_CIF if ext == "cif" else RCSB_PDB).format(pdb_id=pdb_id)
    req = urllib.request.Request(url, headers={"User-Agent": "NASTr/0.1 (nucleic-acid-structure-analysis)"})
    with urllib.request.urlopen(req, timeout=45) as response: data = response.read()
    if not data or len(data) < 100: raise ValueError(f"RCSB returned an empty or incomplete {ext.upper()} file for {pdb_id}.")
    fd, path = tempfile.mkstemp(prefix=f"nastr_{pdb_id}_", suffix=f".{ext}")
    with os.fdopen(fd, "wb") as handle: handle.write(data)
    return path, url

def save_upload(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".pdb", ".ent", ".cif", ".mmcif", ".gz"}: raise ValueError("Supported formats: PDB, ENT, CIF, mmCIF and gzip-compressed coordinate files.")
    fd, path = tempfile.mkstemp(prefix="nastr_upload_", suffix=suffix)
    with os.fdopen(fd, "wb") as handle: handle.write(uploaded_file.getbuffer())
    return path

def run_analysis(path: str, model: int = 1, min_bp: int = 4, dna_only: bool = False, curves_fit: bool = True, multiplexes: bool = True, run_native: bool = False):
    return analyze_pdb(path, model=model, min_bp=min_bp, dna_only=dna_only, curves_fit=curves_fit, multiplexes=multiplexes, run_native=run_native)

def get_helix(result: dict, index: int = 0):
    helices = result.get("helices", [])
    return helices[min(max(index, 0), len(helices)-1)] if helices else None

def engine_tables(helix_result, engine: str) -> dict[str, pd.DataFrame]:
    if helix_result is None: return {}
    raw = helix_result.results.get(engine, {}); out = {}
    for key, value in raw.items():
        if isinstance(value, pd.DataFrame) and not value.empty: out[key] = value.copy()
    if engine == "Curves+" and "step" in out:
        step = out["step"]
        hcols = [c for c in ("H-Ris", "H-Twi") if c in step.columns]
        if hcols:
            h = step[[c for c in ("step", "name", *hcols) if c in step.columns]].copy()
            h = h.rename(columns={"H-Ris": "h-Rise", "H-Twi": "h-Twist"})
            out["helical"] = h
    if engine == "Curves+" and helix_result.axis is not None and not helix_result.axis.empty: out["axis"] = helix_result.axis.copy()
    if engine == "Curves+" and helix_result.backbone:
        out["backbone"] = pd.concat(helix_result.backbone, keys=range(1, len(helix_result.backbone)+1), names=["strand", "row"]).reset_index(level=0)
    return out

def compare_structures(result_a: dict, result_b: dict, engine: str = "3DNA", helix_index: int = 0) -> dict:
    """Ordinal comparison only; sequence-aware alignment is a later milestone."""
    ha, hb = get_helix(result_a, helix_index), get_helix(result_b, helix_index)
    if ha is None or hb is None: return {"tables": {}, "warning": "A selected helix was not detected in one or both structures."}
    ta, tb = engine_tables(ha, engine), engine_tables(hb, engine); merged = {}
    for key in set(ta).intersection(tb):
        a, b = ta[key], tb[key]
        numeric = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
        n = min(len(a), len(b))
        if not numeric or n == 0: continue
        rows = []
        for col in numeric:
            av = pd.to_numeric(a[col].iloc[:n], errors="coerce").to_numpy(); bv = pd.to_numeric(b[col].iloc[:n], errors="coerce").to_numpy(); d = bv-av
            rows.append({"parameter": col, "n": int(pd.Series(d).notna().sum()), "mean_A": float(pd.Series(av).mean()), "mean_B": float(pd.Series(bv).mean()), "mean_delta_B_minus_A": float(pd.Series(d).mean()), "MAE": float(pd.Series(d).abs().mean()), "RMSE": float((pd.Series(d).pow(2).mean())**0.5)})
        merged[key] = pd.DataFrame(rows)
    return {"tables": merged, "warning": "Rows are compared by ordinal position, not by sequence-aware residue alignment. Interpret only when helix correspondence is biologically appropriate."}

def export_result(result: dict, output_dir: str): return export(result, output_dir)


def compare_structures_sequence_aware(result_a: dict, result_b: dict, engine: str = "3DNA", helix_index_a: int = 0, helix_index_b: int = 0):
    """Sequence-aware comparison using global alignment of the first helix strand."""
    from advanced_analysis import sequence_aware_compare
    return sequence_aware_compare(result_a, result_b, engine, helix_index_a, helix_index_b, engine_tables)


def build_interaction_graph_for_helix(helix_result):
    """Build candidate interaction graph for one detected helix."""
    from advanced_analysis import build_interaction_graph
    if helix_result is None:
        raise ValueError("A detected helix is required.")
    return build_interaction_graph(helix_result.helix)


def export_compatibility_result(result: dict, output_dir: str):
    """Export engine-specific legacy-oriented tables and a provenance manifest."""
    from compatibility import export_compatibility
    return export_compatibility(result, output_dir)


def build_whole_structure_interactions(path: str, model: int = 1, **kwargs):
    """Run generalized interaction analysis across every recognized nucleotide."""
    from nustruct_core.structure import read_structure
    from whole_structure_interactions import detect_whole_structure_interactions
    residues = read_structure(path, model=model)
    return detect_whole_structure_interactions(residues, **kwargs)


def benchmark_interactions_dssr(graph: dict, json_path: str):
    from whole_structure_interactions import compare_interactions_to_dssr
    return compare_interactions_to_dssr(graph, json_path)


def run_dssr_reference(path: str, output_json_path: str, executable=None):
    from whole_structure_interactions import run_dssr_reference as _run
    return _run(path, output_json_path, executable=executable)
