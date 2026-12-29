from pathlib import Path
import json
import pandas as pd
from nustruct_core.pipeline import analyze_pdb
from engine import engine_tables, compare_structures_sequence_aware, build_interaction_graph_for_helix, export_compatibility_result
from parameter_registry import PARAMETERS, available_parameters

EX=Path(__file__).resolve().parents[1]/"examples"

def test_registry_maps_every_numeric_engine_output_column():
    result=analyze_pdb(EX/"1bna.pdb",min_bp=4,dna_only=True,multiplexes=False)
    hr=result["helices"][0]
    for engine in ("3DNA","Curves+","NUPARM"):
        tables=engine_tables(hr,engine)
        mapped={(p.engine_columns[engine][0],p.engine_columns[engine][1]) for p in PARAMETERS if engine in p.engine_columns and p.status=="implemented"}
        for table,df in tables.items():
            if not isinstance(df,pd.DataFrame): continue
            for col in df.columns:
                if col in {"bp","step","level","name","pair","base","strand","row"}: continue
                if pd.api.types.is_numeric_dtype(df[col]):
                    assert (table,col) in mapped, f"Unregistered numeric output: {engine}/{table}/{col}"
        assert available_parameters(engine,tables)

def test_sequence_aware_self_comparison_is_zero_delta():
    result=analyze_pdb(EX/"1bna.pdb",min_bp=4,dna_only=True,multiplexes=False)
    comp=compare_structures_sequence_aware(result,result,"3DNA")
    assert comp["identity_fraction"]==1.0
    assert comp["pair_origin_aligned_RMSD_A"] < 1e-8
    assert not comp["parameter_summary"].empty
    assert comp["parameter_summary"]["MAE"].max() < 1e-10

def test_interaction_graph_has_typed_edges_and_explicit_limits():
    result=analyze_pdb(EX/"1bna.pdb",min_bp=4,dna_only=True,multiplexes=False)
    graph=build_interaction_graph_for_helix(result["helices"][0])
    assert len(graph["nodes"])==24
    assert len(graph["edges"])>0
    assert "type" in graph["edges"].columns
    assert "evidence_source" in graph["edges"].columns
    assert graph["limitations"]

def test_legacy_compatibility_export_has_manifest_and_engine_tables(tmp_path):
    result=analyze_pdb(EX/"1bna.pdb",min_bp=4,dna_only=True,multiplexes=False)
    paths=export_compatibility_result(result,str(tmp_path))
    manifest=tmp_path/"NASTr_compatibility_manifest.json"
    assert manifest.exists() and paths
    data=json.loads(manifest.read_text())
    assert "not claimed to be byte-identical" in data["claim"]
    assert (tmp_path/"3DNA").exists()
    assert (tmp_path/"Curvesplus").exists()
    assert (tmp_path/"NUPARM").exists()


def test_whole_structure_interaction_engine_scans_all_nucleotides():
    from pathlib import Path
    from nustruct_core.structure import read_structure
    from whole_structure_interactions import detect_whole_structure_interactions
    root = Path(__file__).resolve().parents[1]
    residues = read_structure(root / "examples" / "1aoi_nucleosome.pdb")
    graph = detect_whole_structure_interactions(residues)
    assert graph["summary"]["nucleotide_residues"] > 200
    assert graph["summary"]["donor_acceptor_contacts"] > 0
    assert graph["summary"]["residue_pair_interactions"] > 0
    assert {"residue_1", "residue_2", "donor_atom", "acceptor_atom", "distance_A"}.issubset(graph["donor_acceptor_contacts"].columns)
    assert "cis_trans_geometry" in graph["base_interactions"].columns
    assert "central_edge_to_partner_1" in graph["base_triples"].columns or graph["base_triples"].empty


def test_dssr_normalized_reference_pair_metrics(tmp_path):
    import pandas as pd
    from nustruct_core.structure import read_structure
    from whole_structure_interactions import detect_whole_structure_interactions, compare_interactions_to_dssr
    root = Path(__file__).resolve().parents[1]
    graph = detect_whole_structure_interactions(read_structure(root / "examples" / "1bna.pdb"))
    assert not graph["base_interactions"].empty
    row = graph["base_interactions"].iloc[0]
    ref = pd.DataFrame([{"residue_1": row.residue_1, "residue_2": row.residue_2,
                         "edge_1": row.edge_1, "edge_2": row.edge_2,
                         "cis_trans_geometry": row.cis_trans_geometry}])
    path = tmp_path / "reference.csv"
    ref.to_csv(path, index=False)
    metrics = compare_interactions_to_dssr(graph, str(path))
    assert metrics["matched_pairs"] == 1
    assert metrics["pair_precision"] > 0
    assert metrics["edge_classification_exact_match_fraction"] == 1.0
