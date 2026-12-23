"""Minimal smoke test for the bundled computational core (no Streamlit required)."""
from pathlib import Path
from nustruct_core.pipeline import analyze_pdb
p = Path(__file__).resolve().parents[1] / "examples" / "1bna.pdb"
r = analyze_pdb(p, min_bp=4, dna_only=True, multiplexes=True)
assert r["n_nucleotides"] > 0
assert len(r["helices"]) >= 1
h = r["helices"][0]
assert "3DNA" in h.results and "Curves+" in h.results and "NUPARM" in h.results
assert len(h.steps) > 0
print({"nucleotides": r["n_nucleotides"], "pairs": r["n_pairs"], "helices": len(r["helices"]), "steps": len(h.steps), "engines": list(h.results)})
