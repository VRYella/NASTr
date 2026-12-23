"""Whole-structure nucleotide interaction analysis.

This module performs sparse all-residue base-contact screening, chemically
restricted donor/acceptor matching, explicit-H angle checks when hydrogens are
present, base-edge assignment, geometric cis/trans proxy assignment, and
conservative higher-order motif candidate extraction. It deliberately labels
unvalidated geometries as candidates rather than experimentally established
hydrogen bonds.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import math
import numpy as np
import pandas as pd

# Heavy-atom roles for canonical bases. Atom names are standard PDB names.
DONORS = {
    "A": {"N6"}, "G": {"N1", "N2"}, "C": {"N4"},
    "T": {"N3"}, "U": {"N3"}, "I": {"N1", "N2"},
}
ACCEPTORS = {
    "A": {"N1", "N3", "N7"}, "G": {"O6", "N3", "N7"},
    "C": {"O2", "N3"}, "T": {"O2", "O4"},
    "U": {"O2", "O4"}, "I": {"O6", "N3", "N7"},
}
# Atom-to-edge membership. Ambiguous atoms are retained as ambiguous rather
# than arbitrarily assigned to one edge.
EDGE_ATOMS = {
    "A": {"Watson-Crick": {"N1", "N6"}, "Hoogsteen": {"N7", "N6"}, "Sugar": {"N3", "C2"}},
    "G": {"Watson-Crick": {"O6", "N1", "N2"}, "Hoogsteen": {"O6", "N7"}, "Sugar": {"N3", "C2"}},
    "C": {"Watson-Crick": {"N3", "O2", "N4"}, "Hoogsteen": {"N4", "C5", "C6"}, "Sugar": {"O2"}},
    "T": {"Watson-Crick": {"N3", "O2", "O4"}, "Hoogsteen": {"O4", "C5", "C6"}, "Sugar": {"O2"}},
    "U": {"Watson-Crick": {"N3", "O2", "O4"}, "Hoogsteen": {"O4", "C5", "C6"}, "Sugar": {"O2"}},
    "I": {"Watson-Crick": {"O6", "N1", "N2"}, "Hoogsteen": {"O6", "N7"}, "Sugar": {"N3", "C2"}},
}
BASE_RING = {
    "A": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"],
    "G": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"],
    "C": ["N1", "C2", "N3", "C4", "C5", "C6"],
    "T": ["N1", "C2", "N3", "C4", "C5", "C6"],
    "U": ["N1", "C2", "N3", "C4", "C5", "C6"],
    "I": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"],
}
GLYCOSIDIC = {"A": "N9", "G": "N9", "I": "N9", "C": "N1", "T": "N1", "U": "N1"}


def _unit(v):
    n = float(np.linalg.norm(v))
    return np.asarray(v, float) / n if n > 1e-10 else np.zeros(3)


def _base_atoms(res):
    # Sugar/backbone atoms excluded; remaining ring/substituent atoms define
    # a practical centroid for neighbourhood search.
    return {k: np.asarray(v, float) for k, v in res.atoms.items()
            if not k.startswith("H") and k not in {"P", "OP1", "OP2", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"}}


def _base_frame(res):
    ring = BASE_RING.get(res.base, [])
    xyz = np.array([res.atoms[a] for a in ring if a in res.atoms], float)
    if len(xyz) < 3:
        return None, None, None
    center = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz - center, full_matrices=False)
    normal = _unit(vt[-1])
    return center, normal, xyz


def _edge(base, atom):
    hits = [e for e, atoms in EDGE_ATOMS.get(base, {}).items() if atom in atoms]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return "Ambiguous (" + "/".join(hits) + ")"
    return "Unassigned"


def _explicit_h_angle(res, donor_atom, acceptor_xyz):
    d = np.asarray(res.atoms[donor_atom], float)
    hs = [(name, np.asarray(xyz, float)) for name, xyz in res.atoms.items()
          if name.upper().startswith("H") and np.linalg.norm(np.asarray(xyz)-d) <= 1.25]
    if not hs:
        return None, None
    name, h = min(hs, key=lambda z: np.linalg.norm(z[1]-d))
    v1, v2 = d-h, np.asarray(acceptor_xyz, float)-h
    den = np.linalg.norm(v1)*np.linalg.norm(v2)
    if den < 1e-9:
        return name, None
    angle = math.degrees(math.acos(float(np.clip(np.dot(v1, v2)/den, -1, 1))))
    return name, angle


def _cis_trans_proxy(a, b):
    """Geometric cis/trans proxy; not a full Leontis-Westhof classifier."""
    ga, gb = GLYCOSIDIC.get(a.base), GLYCOSIDIC.get(b.base)
    required = (ga, gb, "C1'")
    if any(x not in a.atoms for x in (ga, "C1'")) or any(x not in b.atoms for x in (gb, "C1'")):
        return "undetermined"
    axis = np.asarray(b.atoms[gb])-np.asarray(a.atoms[ga])
    va = np.asarray(a.atoms["C1'"])-np.asarray(a.atoms[ga])
    vb = np.asarray(b.atoms["C1'"])-np.asarray(b.atoms[gb])
    sa, sb = float(np.dot(va, axis)), float(np.dot(vb, axis))
    if abs(sa) < 0.15 or abs(sb) < 0.15:
        return "undetermined"
    return "cis-like" if sa*sb < 0 else "trans-like"


def _cell(x, width):
    return tuple(np.floor(np.asarray(x)/width).astype(int))


def _nearby_pairs(centers, cutoff):
    grid = defaultdict(list)
    for i, c in enumerate(centers):
        if c is not None:
            grid[_cell(c, cutoff)].append(i)
    seen = set()
    for cell, ids in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    other = (cell[0]+dx, cell[1]+dy, cell[2]+dz)
                    for i in ids:
                        for j in grid.get(other, []):
                            if j <= i or (i, j) in seen:
                                continue
                            seen.add((i, j))
                            if np.linalg.norm(centers[i]-centers[j]) <= cutoff:
                                yield i, j


def detect_whole_structure_interactions(residues, *, base_neighbour_cutoff=13.0,
                                        donor_acceptor_cutoff=3.6,
                                        min_dha_angle=120.0,
                                        stack_min=3.0, stack_max=4.6,
                                        plane_rms_max=1.0,
                                        include_stacking=True,
                                        include_donor_acceptor=True,
                                        include_higher_order=True,
                                        classify_edges=True):
    """Analyze all recognized nucleotide residues in one coordinate model.

    Returns node, donor/acceptor contact, residue-pair, stacking, triple and
    quartet tables. Candidate edge classification and motif calls include
    explicit evidence fields and conservative uncertainty labels.
    """
    from nustruct_core.structure import identify_base
    nts = []
    for r in residues:
        if not getattr(r, "base", ""):
            r.base = identify_base(r)
        # Hypoxanthine/inosine residues can be returned as G by a purine
        # fallback based on O6. Preserve the chemically distinct I identity.
        if r.resname.upper() in {"I", "INO", "DI", "5IO"} and "N2" not in r.atoms:
            r.base = "I"
        if getattr(r, "base", "") in EDGE_ATOMS and "C1'" in r.atoms:
            nts.append(r)
    nodes, centers, normals, ring_xyz = [], [], [], []
    for i, r in enumerate(nts):
        c, n, xyz = _base_frame(r)
        centers.append(c)
        normals.append(n)
        ring_xyz.append(xyz)
        nodes.append({"node_id": i, "residue_id": r.label, "chain": r.chain,
                      "resname": r.resname, "base": r.base, "modified": bool(r.modified),
                      "order": r.order, "has_explicit_hydrogens": any(x.startswith("H") for x in r.atoms)})

    contacts = []
    pair_contacts = defaultdict(list)
    pair_edge_roles = defaultdict(lambda: defaultdict(set))
    for i, j in _nearby_pairs(centers, base_neighbour_cutoff):
        a, b = nts[i], nts[j]
        if centers[i] is None or centers[j] is None:
            continue
        if np.linalg.norm(normals[i]) < .5 or np.linalg.norm(normals[j]) < .5:
            continue
        # Directed donor->acceptor search, both residue directions.
        for di, ai, donor_res, acceptor_res in (((i, j, a, b), (j, i, b, a)) if include_donor_acceptor else ()):
            for dn in DONORS.get(donor_res.base, set()):
                if dn not in donor_res.atoms:
                    continue
                dxyz = np.asarray(donor_res.atoms[dn], float)
                for an in ACCEPTORS.get(acceptor_res.base, set()):
                    if an not in acceptor_res.atoms:
                        continue
                    axyz = np.asarray(acceptor_res.atoms[an], float)
                    dist = float(np.linalg.norm(dxyz-axyz))
                    if dist > donor_acceptor_cutoff:
                        continue
                    hname, angle = _explicit_h_angle(donor_res, dn, axyz)
                    angle_status = ("explicit-H angle passed" if angle is not None and angle >= min_dha_angle
                                    else "explicit-H angle below threshold" if angle is not None
                                    else "angle unavailable: no assignable explicit H")
                    d_edge, a_edge = (_edge(donor_res.base, dn), _edge(acceptor_res.base, an)) if classify_edges else ("Not classified", "Not classified")
                    row = {"residue_1": nts[di].label, "residue_2": nts[ai].label,
                           "node_1": di, "node_2": ai, "donor_atom": dn,
                           "acceptor_atom": an, "distance_A": round(dist, 3),
                           "donor_edge": d_edge, "acceptor_edge": a_edge,
                           "D_H_A_angle_deg": round(angle, 2) if angle is not None else np.nan,
                           "hydrogen_atom": hname or "", "directionality_status": angle_status,
                           "interaction_type": "donor-acceptor candidate",
                           "chemical_validation": "distance + canonical atom-role template; protonation/tautomer not modelled"}
                    contacts.append(row)
                    key = tuple(sorted((di, ai)))
                    pair_contacts[key].append(row)
                    pair_edge_roles[key][d_edge].add(dn)
                    pair_edge_roles[key][a_edge].add(an)

    pair_rows = []
    for (i, j), rows in pair_contacts.items():
        # Edge identity is reported independently for each residue; an atom
        # can belong to more than one conventional edge in this simple map.
        e1, e2 = set(), set()
        for x in rows:
            if x["node_1"] == i: e1.add(x["donor_edge"])
            else: e1.add(x["acceptor_edge"])
            if x["node_1"] == j: e2.add(x["donor_edge"])
            else: e2.add(x["acceptor_edge"])
        e1, e2 = sorted(e1), sorted(e2)
        best = min(rows, key=lambda x: x["distance_A"])
        pair_rows.append({"node_1": i, "node_2": j, "residue_1": nts[i].label,
                          "residue_2": nts[j].label, "base_pair_type": nts[i].base+nts[j].base,
                          "edge_1": ";".join(e1), "edge_2": ";".join(e2),
                          "interaction_count": len(rows), "min_DA_distance_A": best["distance_A"],
                          "cis_trans_geometry": _cis_trans_proxy(nts[i], nts[j]),
                          "classification": "multi-contact base interaction candidate"})

    stacking = []
    if include_stacking:
        for i, j in _nearby_pairs(centers, base_neighbour_cutoff):
            if centers[i] is None or centers[j] is None or np.linalg.norm(normals[i]) < .5 or np.linalg.norm(normals[j]) < .5:
                continue
            d = float(np.linalg.norm(centers[i]-centers[j]))
            dot = float(np.clip(abs(np.dot(normals[i], normals[j])), -1, 1))
            angle = math.degrees(math.acos(dot))
            axial = abs(float(np.dot(centers[j]-centers[i], normals[i])))
            lateral = float(np.linalg.norm((centers[j]-centers[i])-np.dot(centers[j]-centers[i], normals[i])*normals[i]))
            if stack_min <= axial <= stack_max and angle <= 35 and lateral <= 5.5:
                stacking.append({"node_1": i, "node_2": j, "residue_1": nts[i].label,
                                 "residue_2": nts[j].label, "centroid_distance_A": round(d, 3),
                                 "interplanar_angle_deg": round(angle, 2), "axial_separation_A": round(axial, 3),
                                 "lateral_offset_A": round(lateral, 3),
                                 "classification": "stacking geometry candidate"})

    # Triplets require a central nucleotide to contact two partners through
    # distinct base edges. This is still a candidate topology, not a full
    # Leontis-Westhof triple classifier.
    adjacency = defaultdict(set)
    for i, j in pair_contacts:
        adjacency[i].add(j); adjacency[j].add(i)
    triples, triple_seen = [], set()
    for center, neighbours in (adjacency.items() if include_higher_order else []):
        for i, j in combinations(sorted(neighbours), 2):
            group = tuple(sorted((center, i, j)))
            if group in triple_seen:
                continue
            triple_seen.add(group)
            pair_i = pair_contacts.get(tuple(sorted((center, i))), [])
            pair_j = pair_contacts.get(tuple(sorted((center, j))), [])
            if len(pair_i) < 2 or len(pair_j) < 2:
                continue
            def center_edges(rows):
                out = set()
                for c in rows:
                    out.add(c["donor_edge"] if c["node_1"] == center else c["acceptor_edge"])
                return {x for x in out if x in {"Watson-Crick", "Hoogsteen", "Sugar"}}
            ei, ej = center_edges(pair_i), center_edges(pair_j)
            if not ei or not ej or not (ei - ej or ej - ei):
                continue
            # Reject highly separated/non-coplanar residue triads.
            xyz = np.vstack([centers[k] for k in group])
            if max(np.linalg.norm(xyz[x]-xyz[y]) for x,y in combinations(range(3),2)) > 13.0:
                continue
            _, _, vt = np.linalg.svd(xyz-xyz.mean(0), full_matrices=False)
            triad_rms = float(np.sqrt(np.mean(((xyz-xyz.mean(0)) @ vt[-1])**2)))
            triples.append({"node_ids": group, "residues": [nts[k].label for k in group],
                            "base_composition": "".join(nts[k].base for k in group),
                            "central_residue": nts[center].label,
                            "central_edge_to_partner_1": ";".join(sorted(ei)),
                            "central_edge_to_partner_2": ";".join(sorted(ej)),
                            "supporting_pair_edges": 2,
                            "supporting_contacts": len(pair_i)+len(pair_j),
                            "triad_centroid_plane_rms_A": round(triad_rms, 3),
                            "classification": "two-partner base-triplet topology candidate; independent validation required"})

    # Quartet: four G residues with a four-cycle of G-G contacts. Each G must
    # have two partners in the candidate cycle; all four ring planes should be
    # approximately parallel and their centroids approximately coplanar.
    gnodes = [i for i, r in enumerate(nts) if r.base == "G" and "N2" in r.atoms]
    g_adj = {i: set(j for j in adjacency[i] if j in gnodes) for i in gnodes}
    quartets, qseen = [], set()
    for quad in (combinations(gnodes, 4) if include_higher_order else []):
        q = set(quad)
        edges = [(i, j) for i, j in combinations(quad, 2) if j in g_adj[i]]
        if len(edges) != 4 or any(sum(1 for x, y in edges if i in (x, y)) != 2 for i in quad):
            continue
        if any(not any({"N1", "O6"}.issubset({c["donor_atom"], c["acceptor_atom"]}) or
                       {"N2", "N7"}.issubset({c["donor_atom"], c["acceptor_atom"]})
                       for c in pair_contacts[(min(i,j), max(i,j))]) for i,j in edges):
            continue
        xyz = np.vstack([centers[i] for i in quad])
        _, _, vt = np.linalg.svd(xyz-xyz.mean(0), full_matrices=False)
        plane_rms = float(np.sqrt(np.mean(((xyz-xyz.mean(0)) @ vt[-1])**2)))
        parallel = [abs(float(np.dot(normals[i], normals[j]))) for i, j in combinations(quad, 2)]
        min_parallel = min(parallel)
        if plane_rms > plane_rms_max or min_parallel < math.cos(math.radians(30)):
            continue
        qkey = tuple(sorted(quad))
        if qkey in qseen:
            continue
        qseen.add(qkey)
        quartets.append({"node_ids": qkey, "residues": [nts[k].label for k in qkey],
                         "guanine_count": 4, "G-G_cycle_edges": len(edges),
                         "plane_rms_deviation_A": round(plane_rms, 3),
                         "minimum_base_normal_alignment": round(min_parallel, 3),
                         "classification": "G-quartet candidate; cyclic Hoogsteen topology inferred from atom contacts"})

    node_df = pd.DataFrame(nodes)
    contact_df = pd.DataFrame(contacts)
    pair_df = pd.DataFrame(pair_rows)
    stack_df = pd.DataFrame(stacking)
    triple_df = pd.DataFrame(triples)
    quartet_df = pd.DataFrame(quartets)
    return {"nodes": node_df, "donor_acceptor_contacts": contact_df,
            "base_interactions": pair_df, "stacking_candidates": stack_df,
            "base_triples": triple_df, "g_quartets": quartet_df,
            "summary": {"nucleotide_residues": len(node_df), "donor_acceptor_contacts": len(contact_df),
                        "residue_pair_interactions": len(pair_df), "stacking_candidates": len(stack_df),
                        "base_triple_candidates": len(triple_df), "g_quartet_candidates": len(quartet_df)},
            "method": {"scope": "all recognized nucleotide residues in the selected coordinate model",
                       "search": "3D spatial hash over base centroids followed by atom-level donor/acceptor screening",
                       "hydrogen_bonds": "Explicit D-H-A angles are evaluated only when a hydrogen atom is present and assignable; otherwise directionality is unavailable.",
                       "cis_trans": "cis-like/trans-like is a geometric proxy, not a validated Leontis-Westhof cis/trans assignment.",
                       "edge_classification": "Atom-edge membership is a first-pass canonical-base mapping; ambiguous atoms remain flagged.",
                       "triples": "Require at least two pairwise nucleotide contact edges; not a canonical triple classifier.",
                       "quartets": "Require four guanines, a four-cycle of G-G contact edges, Hoogsteen-relevant atom pairs, approximately parallel base normals and centroid coplanarity.",
                       "limitations": "No protonation/tautomer inference, no energy model, no complete modified-base chemistry, and no claim of equivalence to DSSR."}}


def compare_interactions_to_dssr(our_graph, dssr_json_path):
    """Compare NASTr interaction assignments with DSSR JSON or normalized CSV.

    CSV reference columns: residue_1,residue_2 (required), edge_1,edge_2,
    cis_trans_geometry (optional). JSON support is deliberately conservative
    and extracts common DSSR `pairs` records. Pair metrics are only meaningful
    after exact residue-identifier normalization.
    """
    from pathlib import Path
    path = str(dssr_json_path)
    if Path(path).suffix.lower() == ".csv":
        ref_df = pd.read_csv(path)
        required = {"residue_1", "residue_2"}
        if not required.issubset(ref_df.columns):
            raise ValueError("Normalized DSSR CSV must contain residue_1 and residue_2 columns.")
        ref_rows = ref_df.to_dict("records")
        source_format = "normalized CSV"
    else:
        import json
        with open(path, encoding="utf-8") as fh:
            ref = json.load(fh)
        ref_rows = []
        for item in ref.get("pairs", []) if isinstance(ref, dict) else []:
            if not isinstance(item, dict):
                continue
            a = item.get("nt1") or item.get("nt1_id") or item.get("nt1_full")
            b = item.get("nt2") or item.get("nt2_id") or item.get("nt2_full")
            if a and b:
                ref_rows.append({"residue_1": str(a), "residue_2": str(b),
                                 "edge_1": item.get("edge1") or item.get("edge_1"),
                                 "edge_2": item.get("edge2") or item.get("edge_2"),
                                 "cis_trans_geometry": item.get("orientation") or item.get("cis_trans")})
        source_format = "DSSR JSON"
    def norm_pair(a, b):
        return tuple(sorted((str(a).strip(), str(b).strip())))
    ref_map = {}
    for row in ref_rows:
        ref_map[norm_pair(row["residue_1"], row["residue_2"])] = row
    our_rows = []
    for _, row in our_graph["base_interactions"].iterrows():
        our_rows.append({"residue_1": str(row.residue_1), "residue_2": str(row.residue_2),
                         "edge_1": str(row.edge_1), "edge_2": str(row.edge_2),
                         "cis_trans_geometry": str(row.cis_trans_geometry)})
    our_map = {norm_pair(x["residue_1"], x["residue_2"]): x for x in our_rows}
    ours, refs = set(our_map), set(ref_map)
    matched = ours & refs
    tp, fp, fn = len(matched), len(ours-refs), len(refs-ours)
    precision = tp/(tp+fp) if tp+fp else float("nan")
    recall = tp/(tp+fn) if tp+fn else float("nan")
    f1 = 2*precision*recall/(precision+recall) if np.isfinite(precision+recall) and precision+recall else float("nan")
    edge_compared = edge_correct = orientation_compared = orientation_correct = 0
    for key in matched:
        ours_row, ref_row = our_map[key], ref_map[key]
        if ref_row.get("edge_1") not in (None, "") and ref_row.get("edge_2") not in (None, ""):
            edge_compared += 1
            oe = {ours_row["edge_1"].lower(), ours_row["edge_2"].lower()}
            re = {str(ref_row["edge_1"]).lower(), str(ref_row["edge_2"]).lower()}
            edge_correct += int(oe == re)
        if ref_row.get("cis_trans_geometry") not in (None, ""):
            orientation_compared += 1
            orientation_correct += int(ours_row["cis_trans_geometry"].lower() == str(ref_row["cis_trans_geometry"]).lower())
    return {"reference_format": source_format, "reference_pairs": len(refs), "nastr_pairs": len(ours),
            "matched_pairs": tp, "false_positive_pairs": fp, "false_negative_pairs": fn,
            "pair_precision": precision, "pair_recall": recall, "pair_F1": f1,
            "edge_classification_compared_pairs": edge_compared,
            "edge_classification_exact_match_fraction": edge_correct/edge_compared if edge_compared else float("nan"),
            "cis_trans_compared_pairs": orientation_compared,
            "cis_trans_exact_match_fraction": orientation_correct/orientation_compared if orientation_compared else float("nan"),
            "unmatched_nastr_pair_examples": list(ours-refs)[:20],
            "unmatched_reference_pair_examples": list(refs-ours)[:20],
            "note": "Metrics are valid only after residue identifiers are normalized to the same chain/sequence/insertion-code convention. DSSR JSON parsing is conservative; normalized CSV is recommended for edge and cis/trans benchmarking."}


def run_dssr_reference(structure_path, output_json_path, executable=None):
    """Run a locally installed DSSR executable and save its JSON reference.

    This is optional and intended for a user-managed DSSR installation. The
    executable is never bundled with NASTr. Raises a clear error when absent.
    """
    import os, shutil, subprocess
    exe = executable or shutil.which("x3dna-dssr") or shutil.which("dssr")
    if not exe:
        raise FileNotFoundError("DSSR executable not found. Install DSSR locally and ensure x3dna-dssr is on PATH, or upload a DSSR JSON export.")
    cmd = [exe, f"-i={os.path.abspath(structure_path)}", "--json", f"-o={os.path.abspath(output_json_path)}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"DSSR returned exit code {proc.returncode}: {(proc.stderr or proc.stdout)[-2000:]}")
    if not os.path.isfile(output_json_path) or os.path.getsize(output_json_path) == 0:
        raise RuntimeError("DSSR completed without producing a non-empty JSON output file.")
    return {"command": cmd, "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:], "json_path": output_json_path}
