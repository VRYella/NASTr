from pathlib import Path
import pytest
from nustruct_core.pipeline import analyze_pdb
from engine import compare_structures

EX = Path(__file__).resolve().parents[1] / "examples"

@pytest.mark.parametrize("filename, expected_bp", [
    ("1bna.pdb", 12),
    ("355d.pdb", 12),
    ("fiber_A-DNA_18bp.pdb", 18),
    ("fiber_Z-DNA_20bp.pdb", 20),
])
def test_duplex_examples(filename, expected_bp):
    result = analyze_pdb(EX / filename, min_bp=4, dna_only=True, multiplexes=False)
    assert result["helices"]
    assert result["helices"][0].helix.nbp == expected_bp
    assert {"3DNA", "Curves+", "NUPARM"}.issubset(result["helices"][0].results)

@pytest.mark.parametrize("filename, expected_strands", [
    ("fiber_TAT_triplex.pdb", 3),
    ("fiber_polyI_quadruplex.pdb", 4),
])
def test_higher_order_examples(filename, expected_strands):
    result = analyze_pdb(EX / filename, min_bp=4, dna_only=False, multiplexes=True)
    assert result["multiplexes"]
    assert result["multiplexes"][0].multiplex.nst == expected_strands

def test_protein_bound_dna_example():
    result = analyze_pdb(EX / "1tc3_complex.pdb", min_bp=4, dna_only=False, multiplexes=False)
    assert result["helices"] and result["helices"][0].helix.nbp == 19

def test_nucleosome_example():
    result = analyze_pdb(EX / "1aoi_nucleosome.pdb", min_bp=4, dna_only=True, multiplexes=False)
    assert result["helices"] and result["helices"][0].helix.nbp == 146

def test_structure_comparison_returns_explicit_warning():
    a = analyze_pdb(EX / "1bna.pdb", min_bp=4, dna_only=True, multiplexes=False)
    b = analyze_pdb(EX / "355d.pdb", min_bp=4, dna_only=True, multiplexes=False)
    result = compare_structures(a, b, "3DNA", 0)
    assert result["tables"]
    assert "ordinal position" in result["warning"]
