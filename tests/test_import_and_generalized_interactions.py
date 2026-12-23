from pathlib import Path
import pandas as pd


def test_streamlit_import_dependencies_are_present():
    import visualization
    assert callable(visualization.parameter_profile)
    assert callable(visualization.multi_engine_profile)
    assert callable(visualization.structure_trace)
    assert callable(visualization.delta_profile)


def test_interaction_graph_retains_atom_level_partner_edges():
    from engine import run_analysis, build_interaction_graph_for_helix
    root = Path(__file__).resolve().parents[1]
    result = run_analysis(str(root / "examples" / "1bna.pdb"))
    graph = build_interaction_graph_for_helix(result["helices"][0])
    edges = graph["edges"]
    assert not edges.empty
    assert "interaction_class" in edges.columns
    assert "donor_residue" in edges.columns
    assert "acceptor_residue" in edges.columns
    contacts = edges[edges["type"] == "donor_acceptor_contact_candidate"]
    assert len(contacts) > 0
    assert contacts["distance_A"].notna().all()
    assert graph["summary"]["candidate_triples"] >= 0
    assert graph["summary"]["candidate_quartets"] >= 0
