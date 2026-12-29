from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from nustruct_core.molecular_graphics import (
    extract_atoms, infer_covalent_bonds, plotly_atomistic_view,
    matplotlib_parameter_figure, rdkit_molecule_svg, frame_svg_string,
)
from nustruct_core.frames import Frame3D

EXAMPLE = Path(__file__).parents[1] / "examples" / "1bna.pdb"


def test_extract_atoms_includes_all_atom_records():
    atoms = extract_atoms(str(EXAMPLE))
    assert len(atoms) > 100
    assert {a["element"] for a in atoms}.issuperset({"C", "N", "O", "P"})
    assert all(np.asarray(a["xyz"]).shape == (3,) for a in atoms)


def test_atomistic_plotly_view_has_element_traces():
    fig, meta = plotly_atomistic_view(str(EXAMPLE), show_bonds=False)
    assert meta["atom_count"] > 100
    assert len(fig.data) >= 4
    assert fig.layout.scene.aspectmode == "data"


def test_bond_inference_returns_bounded_candidate_pairs():
    atoms = extract_atoms(str(EXAMPLE))
    bonds, note = infer_covalent_bonds(atoms)
    assert isinstance(note, str)
    assert all(0 <= i < j < len(atoms) and d > 0 for i, j, d in bonds)


def test_matplotlib_publication_figure():
    df = pd.DataFrame({"step": [1, 2, 3], "roll": [1.0, 2.0, 1.5]})
    fig = matplotlib_parameter_figure(df, "step", "roll")
    assert fig.axes and len(fig.axes[0].lines) == 1
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_rdkit_svg_depiction():
    import xml.etree.ElementTree as ET
    svg = rdkit_molecule_svg("CCO", legend="ethanol")
    ET.fromstring(svg)
    assert "<svg" in svg and "ethanol" in svg


def test_frame_svg_export():
    import xml.etree.ElementTree as ET
    frame = Frame3D(np.eye(3), np.array([1., 2., 3.]), "test")
    svg = frame_svg_string(frame)
    ET.fromstring(svg)
    assert "<svg" in svg and "Origin:" in svg


def test_vtk_scene_image_when_vtk_is_available():
    try:
        import vtk  # noqa: F401
    except ImportError:
        pytest.skip("VTK is not installed")
    from nustruct_core.molecular_graphics import vtk_scene_image
    image, meta = vtk_scene_image(str(EXAMPLE), show_bonds=False, width=420, height=320)
    assert image.shape == (320, 420, 3)
    assert meta["atom_count"] > 100


def test_pyvista_backend_has_clear_optional_dependency_error():
    try:
        import pyvista  # noqa: F401
    except ImportError:
        from nustruct_core.molecular_graphics import pyvista_scene
        with pytest.raises(ImportError, match="requirements-visualization"):
            pyvista_scene(str(EXAMPLE))


def test_chemically_aware_connectivity_uses_templates_not_distance_inference():
    from nustruct_core.molecular_graphics import chemically_aware_bonds
    atoms = extract_atoms(str(EXAMPLE))
    bonds = chemically_aware_bonds(str(EXAMPLE), atoms)
    assert bonds
    assert all(len(b) == 4 and b[3] in {"PDB CONECT", "standard residue template", "sequential-residue template"} for b in bonds)
    # All returned indices are valid and bond lengths are finite and positive.
    assert all(0 <= i < j < len(atoms) and np.isfinite(d) and d > 0 for i, j, d, _ in bonds)


def test_nucleotide_ring_edges_are_atom_name_template_based():
    from nustruct_core.molecular_graphics import nucleotide_ring_edges
    atoms = extract_atoms(str(EXAMPLE))
    edges = nucleotide_ring_edges(atoms)
    assert len(edges) > 100
    assert all(0 <= i < len(atoms) and 0 <= j < len(atoms) and i != j for i, j, _ in edges)


def test_plotly_view_exposes_chemical_connectivity_provenance_and_rings():
    fig, meta = plotly_atomistic_view(str(EXAMPLE), show_bonds=True, show_base_rings=True)
    assert meta["candidate_bond_count"] > 0
    assert meta["base_ring_edges"] > 0
    assert meta["connectivity_sources"]
    assert any("CONECT" in s or "template" in s for s in meta["connectivity_sources"])


def test_pdb_conect_after_endmdl_is_resolved(tmp_path):
    from nustruct_core.molecular_graphics import chemically_aware_bonds
    pdb = tmp_path / "conect_after_endmdl.pdb"
    def atom(serial, name, x):
        return f"ATOM  {serial:5d} {name:4s} ALA A   1    {x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{20.0:6.2f}          {name[0]:>2s}  \n"
    pdb.write_text("MODEL        1\n" + atom(1,"N",0.0) + atom(2,"CA",1.45) + "ENDMDL\nCONECT    1    2\nEND\n")
    atoms = extract_atoms(str(pdb))
    bonds = chemically_aware_bonds(str(pdb), atoms)
    assert any(src == "PDB CONECT" for _, _, _, src in bonds)


def test_mmcif_struct_conn_and_component_bond_orders(tmp_path):
    from nustruct_core.molecular_graphics import mmcif_chemical_connectivity, chemically_aware_bonds
    cif = tmp_path / "ligand_connectivity.cif"
    cif.write_text("""data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
HETATM 1 C C1 LIG A 1 0.000 0.000 0.000 1
HETATM 2 O O1 LIG A 1 1.230 0.000 0.000 1
HETATM 3 N N1 LIG A 1 2.500 0.000 0.000 1
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG C1 O1 DOUB
LIG O1 N1 SING
#
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_auth_comp_id
_struct_conn.ptnr1_auth_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_auth_comp_id
_struct_conn.ptnr2_auth_atom_id
_struct_conn.pdbx_PDB_model_num
cov1 covale A 1 LIG C1 A 1 LIG N1 1
#
""")
    atoms = extract_atoms(str(cif))
    links = mmcif_chemical_connectivity(str(cif), atoms)
    assert len(links) == 3
    assert {x["order"] for x in links if x["source"] == "mmCIF _chem_comp_bond"} == {"DOUB", "SING"}
    assert any(x["source"] == "mmCIF _struct_conn" for x in links)
    bonds = chemically_aware_bonds(str(cif), atoms)
    assert len(bonds) == 3
    assert all("mmCIF" in x[3] for x in bonds)


def test_unknown_modified_nucleotide_does_not_receive_uracil_template(tmp_path):
    from nustruct_core.molecular_graphics import chemically_aware_bonds
    pdb = tmp_path / "modified.pdb"
    lines = []
    atoms = [(1,"P",0.0),(2,"C1'",1.0),(3,"N1",2.0),(4,"C2",3.0)]
    for serial,name,x in atoms:
        element = "P" if name == "P" else ("N" if name == "N1" else "C")
        lines.append(f"HETATM{serial:5d} {name:4s} 5MC A   1    {x:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{20.:6.2f}          {element:>2s}  \n")
    pdb.write_text("".join(lines)+"END\n")
    atoms_out = extract_atoms(str(pdb))
    bonds = chemically_aware_bonds(str(pdb), atoms_out)
    assert not any(src == "standard residue template" for _, _, _, src in bonds)


def test_explicit_element_symbols_distinguish_calcium_from_alpha_carbon(tmp_path):
    pdb = tmp_path / "elements.pdb"
    def line(record, serial, atom, resname, seq, x, element):
        chars = [" "] * 80
        chars[0:6] = list(f"{record:<6}")
        chars[6:11] = list(f"{serial:5d}")
        chars[12:16] = list(f"{atom:>4}")
        chars[17:20] = list(f"{resname:>3}")
        chars[21] = "A"
        chars[22:26] = list(f"{seq:4d}")
        chars[30:38] = list(f"{x:8.3f}")
        chars[38:46] = list(f"{0.0:8.3f}")
        chars[46:54] = list(f"{0.0:8.3f}")
        chars[54:60] = list(f"{1.0:6.2f}")
        chars[60:66] = list(f"{20.0:6.2f}")
        chars[76:78] = list(f"{element:>2}")
        return "".join(chars) + "\n"
    pdb.write_text(line("ATOM", 1, "CA", "ALA", 1, 0.0, "C") +
                   line("HETATM", 2, "CA", "CA", 2, 3.0, "CA") + "END\n")
    atoms = extract_atoms(str(pdb))
    assert [a["element"] for a in atoms] == ["C", "CA"]


def test_dna_residue_geometry_returns_fitted_base_planes():
    from nustruct_core.molecular_graphics import dna_residue_geometry
    atoms = extract_atoms(str(EXAMPLE))
    planes = dna_residue_geometry(atoms)
    assert len(planes) >= 20
    assert all(p["ring_xyz"].shape[1] == 3 for p in planes)
    assert all(np.isfinite(p["plane_rms_A"]) for p in planes)
    assert all(np.isclose(np.linalg.norm(p["normal"]), 1.0) for p in planes)
    assert sum(p["plane_valid"] for p in planes) >= 20


def test_donor_acceptor_candidates_are_qualified_and_geometric():
    from nustruct_core.molecular_graphics import dna_donor_acceptor_candidates
    atoms = extract_atoms(str(EXAMPLE))
    candidates = dna_donor_acceptor_candidates(atoms, cutoff_A=3.6)
    assert candidates
    assert all(0.1 < c["distance_A"] <= 3.6 for c in candidates)
    assert all("not a validated hydrogen bond" in c["validation"] for c in candidates)
    assert all(np.asarray(c["donor_xyz"]).shape == (3,) for c in candidates)


def test_dna_specific_plotly_view_contains_plane_and_contact_overlays():
    from nustruct_core.molecular_graphics import plotly_dna_structural_view
    fig, meta, planes, contacts = plotly_dna_structural_view(
        str(EXAMPLE), show_atoms=True, show_bonds=True, show_base_planes=True,
        show_donor_acceptor_candidates=True)
    assert len(fig.data) > 3
    assert meta["valid_base_plane_count"] >= 20
    assert meta["donor_acceptor_candidate_count"] == len(contacts)
    assert planes and contacts
    assert "not validated hydrogen bonds" in meta["contact_qualification"]


def test_plotly_dna_view_exposes_stable_atom_selection_customdata():
    from nustruct_core.molecular_graphics import plotly_dna_structural_view
    fig, meta, geometry, contacts = plotly_dna_structural_view(str(EXAMPLE), show_bonds=False)
    atom_traces = [trace for trace in fig.data if getattr(trace, "customdata", None) is not None]
    assert atom_traces
    payload = atom_traces[0].customdata[0]
    assert len(payload) == 6
    assert payload[0] and payload[1] and isinstance(payload[2], (int, np.integer))


def test_plotly_selection_payload_and_residue_inspector():
    from nustruct_core.molecular_graphics import (
        parse_plotly_molecular_selection, molecular_selection_report,
        extract_atoms, dna_residue_geometry, dna_donor_acceptor_candidates,
    )
    atoms = extract_atoms(str(EXAMPLE))
    geometry = dna_residue_geometry(atoms)
    contacts = dna_donor_acceptor_candidates(atoms)
    target = geometry[0]["label"]
    atom = next(a for a in atoms if a["residue_label"] == target)
    event = {"selection": {"points": [{"customdata": [target, atom["atom"], atom["residue_index"], atom["chain"], str(atom["resseq"]), atom["resname"]]}]}}
    selected = parse_plotly_molecular_selection(event)
    assert selected["residue_label"] == target
    assert selected["atom_name"] == atom["atom"]
    report = molecular_selection_report(atoms, target, geometry, contacts)
    assert report["atoms"]
    assert report["base_geometry"]["label"] == target
    assert isinstance(report["contacts"], list)


def test_plotly_selection_parser_handles_empty_and_malformed_events():
    from nustruct_core.molecular_graphics import parse_plotly_molecular_selection
    assert parse_plotly_molecular_selection(None) is None
    assert parse_plotly_molecular_selection({"selection": {"points": []}}) is None
    assert parse_plotly_molecular_selection({"selection": {"points": [{"customdata": ["short"]}]}}) is None
