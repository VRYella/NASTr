"""Verification suite for NASTr ChimeraX Studio v1.0 upgrades."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from nustruct_core.templates import canonicalize_residue, load_standard_templates, template_inventory
from nustruct_core.epistemic_mechanics import (
    assemble_cgnaplus_banded_stiffness, compute_origin_reorientation,
    compute_supercoiling_writhe, transform_pdb_text,
)
from nustruct_core.chimerax_viewer import build_chimerax_3dmol_html, build_molstar_viewer_html, build_molviewspec_json
from visualization import parameter_atlas_sunburst
from engine import run_studio_bundle

ROOT = Path(__file__).resolve().parents[1]

def test_templates_loaded():
    tpls = load_standard_templates()
    for b in ("A", "C", "G", "T", "U"):
        assert b in tpls and len(tpls[b]) >= 6
    assert canonicalize_residue("5MC") == ("C", True, False)
    assert canonicalize_residue("DI") == ("G", True, True)
    assert template_inventory()["n_modified_aliases"] >= 790

def test_parameter_circle_assets_present():
    assert (ROOT / "examples" / "nastr_parameter_circle.png").exists()
    assert (ROOT / "examples" / "nastr_parameter_circle.svg").exists()
    assert not (ROOT / "examples" / "nbdcircle.JPG").exists()
    fig = parameter_atlas_sunburst()
    assert len(fig.data) == 1 and fig.data[0].type == "sunburst"

def test_bundle_on_1bna_polyi_and_1kf1():
    b_bna = run_studio_bundle(str(ROOT / "examples" / "1bna.pdb"))
    assert b_bna["helix"] is not None and not b_bna["strain_df"].empty and not b_bna["cdi_df"].empty
    b_q = run_studio_bundle(str(ROOT / "examples" / "fiber_polyI_quadruplex.pdb"))
    assert b_q["nonb"]["n_quartets"] == 10
    b_1kf1 = run_studio_bundle(str(ROOT / "examples" / "benchmarks" / "1KF1.cif"))
    assert b_1kf1["nonb"]["n_quartets"] == 3

def test_reorientation_roundtrip_and_chirality():
    b = run_studio_bundle(str(ROOT / "examples" / "1bna.pdb"))
    tf = compute_origin_reorientation(b["ref_frames_df"], mode="global_helix")
    assert abs(tf.det_R - 1.0) < 1e-9 and tf.ortho_err < 1e-9
    pts = np.array([[1.0, 2.0, 3.0], [10.0, -5.0, 20.0]])
    assert np.max(np.abs(pts - tf.inverse(tf.apply(pts)))) < 1e-9
    out_pdb = transform_pdb_text("ATOM      1  P    DG A   1      10.000  20.000  30.000  1.00 20.00           P\n", tf)
    assert "REMARK 900" in out_pdb

def test_planar_circle_writhe_zero():
    phi = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    pts = np.column_stack([20.0 * np.cos(phi), 20.0 * np.sin(phi), np.zeros_like(phi)])
    w = compute_supercoiling_writhe(pts, np.full(40, 34.3), closed=True)
    assert abs(w["Wr"]) < 1e-10

def test_cgnaplus_block_assembly_shape():
    K = assemble_cgnaplus_banded_stiffness([np.eye(42), np.eye(42)])
    assert K.shape == (66, 66)

def test_viewer_html_and_mvsj():
    pdb_sample = "ATOM      1  P    DG A   1       0.000   0.000   0.000\n"
    assert "3dmol@2.5.5" in build_chimerax_3dmol_html(pdb_sample)
    assert "molstar@5.12.0" in build_molstar_viewer_html(pdb_sample)
    mvsj = json.loads(build_molviewspec_json("1BNA"))
    assert mvsj["kind"] == "single" and "root" in mvsj


def test_bundled_curves_library_autodetected():
    from nustruct_core import curves
    found = curves.find_curves_library()
    assert found is not None and found.endswith("standard_b.lib")
    b = run_studio_bundle(str(ROOT / "examples" / "1bna.pdb"))
    assert "standard_b.lib" in b["core"]["curves_library"]


def test_compatibility_parsers_delegate_cleanly():
    from compatibility import parse_x3dna_out, parse_nuparm_prm, parse_curves_plus_lis
    assert callable(parse_x3dna_out) and callable(parse_nuparm_prm) and callable(parse_curves_plus_lis)
    sample_prm = "BP    1 G:C   0  -10.00   -5.00    2.00   54.00   55.00   10.60    9.90\n"
    parsed_prm = parse_nuparm_prm(sample_prm)
    assert "bp" in parsed_prm and len(parsed_prm["bp"]) == 1
