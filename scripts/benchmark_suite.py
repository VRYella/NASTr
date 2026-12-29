"""Benchmarks NASTr ChimeraX Studio across all example & benchmark structures."""
from __future__ import annotations
import json, resource, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import run_studio_bundle  # noqa: E402

def main() -> None:
    targets = sorted(list((ROOT / "examples").glob("*.pdb")) + list((ROOT / "examples" / "benchmarks").glob("*")))
    rows = []
    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(exist_ok=True)
    for path in targets:
        try:
            b = run_studio_bundle(str(path))
            tel = b["telemetry"]
            rows.append({
                "structure": path.name, "core_ms": tel["core_ms"], "studio_ms": tel["studio_ms"],
                "total_ms": tel["total_ms"], "peak_ram_mb": tel["peak_ram_mb"],
                "n_helices": len(b["core"].get("helices", [])), "n_pairs": b["core"].get("n_pairs", 0),
                "form": b["form_info"].get("form", "n/a"), "n_quartets": b["nonb"]["n_quartets"],
                "n_imotif": b["nonb"]["n_imotif_cc_plus"], "n_modified": b["n_modified_residues"],
                "n_kinks": len(b["kinks"].get("kink_steps", [])), "writhe_Wr": round(b["writhe"]["Wr"], 4),
                "mean_delta_U_kBT": round(b["strain_meta"]["mean_delta_U_kBT"], 3) if b["strain_meta"] else None,
                "n_non_harmonic": b["strain_meta"].get("n_non_harmonic", 0) if b["strain_meta"] else 0,
                "cdi_rows": len(b["cdi_df"]),
            })
        except Exception as exc:
            rows.append({"structure": path.name, "error": str(exc)})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "studio_benchmark.csv", index=False)
    (out_dir / "studio_benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
