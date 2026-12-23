"""First implemented advanced NASTr analyses: sequence-aware comparison and
candidate residue interaction graphs. Candidate contacts are deliberately not
reported as experimentally confirmed hydrogen bonds without explicit hydrogens
or a validated chemical geometry model.
"""
from __future__ import annotations
from itertools import combinations
from collections import defaultdict
import math
import numpy as np
import pandas as pd


def needleman_wunsch(a: str, b: str, match: float=2.0, mismatch: float=-1.0, gap: float=-2.0):
    """Global alignment; returns aligned strings and zero-based A->B mapping."""
    a,b=a.upper(),b.upper(); n,m=len(a),len(b)
    score=np.zeros((n+1,m+1),dtype=float); trace=np.zeros((n+1,m+1),dtype=np.int8)
    score[:,0]=np.arange(n+1)*gap; score[0,:]=np.arange(m+1)*gap
    trace[1:,0]=1; trace[0,1:]=2
    for i in range(1,n+1):
        for j in range(1,m+1):
            vals=(score[i-1,j-1]+(match if a[i-1]==b[j-1] else mismatch),score[i-1,j]+gap,score[i,j-1]+gap)
            k=int(np.argmax(vals)); score[i,j]=vals[k]; trace[i,j]=k
    i,j=n,m; aa=[]; bb=[]; mapping={}
    while i or j:
        t=trace[i,j]
        if i and j and t==0:
            aa.append(a[i-1]); bb.append(b[j-1]); mapping[i-1]=j-1; i-=1; j-=1
        elif i and (j==0 or t==1):
            aa.append(a[i-1]); bb.append("-"); i-=1
        else:
            aa.append("-"); bb.append(b[j-1]); j-=1
    return "".join(reversed(aa)),"".join(reversed(bb)),mapping,float(score[n,m])


def _helix_sequence(helix):
    return "".join(p.i.base for p in helix.pairs)


def _row_index(df, key, value, strand=None):
    if key not in df.columns: return None
    mask=pd.to_numeric(df[key],errors="coerce")==value
    if strand is not None and "strand" in df.columns:
        mask &= pd.to_numeric(df["strand"],errors="coerce")==strand
    hit=df.index[mask]
    return int(hit[0]) if len(hit) else None


def _kabsch_rmsd(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if len(x)<3: return float("nan")
    xc=x.mean(0); yc=y.mean(0); X=x-xc; Y=y-yc
    u,s,vt=np.linalg.svd(X.T@Y); d=np.linalg.det(u@vt); corr=np.diag([1.,1.,np.sign(d)])
    rot=u@corr@vt; fit=X@rot
    return float(np.sqrt(np.mean(np.sum((fit-Y)**2,axis=1))))


def sequence_aware_compare(result_a, result_b, engine="3DNA", helix_index_a=0, helix_index_b=0, engine_tables_fn=None):
    """Compare corresponding parameter rows after global alignment of strand-I sequences."""
    if engine_tables_fn is None:
        from engine import engine_tables as engine_tables_fn
    ha_list=result_a.get("helices",[]); hb_list=result_b.get("helices",[])
    if not (0<=helix_index_a<len(ha_list) and 0<=helix_index_b<len(hb_list)):
        return {"error":"Selected helix is unavailable in one or both structures."}
    ha,hb=ha_list[helix_index_a],hb_list[helix_index_b]
    sa,sb=_helix_sequence(ha.helix),_helix_sequence(hb.helix)
    aa,ab,mapping,score=needleman_wunsch(sa,sb)
    aligned=[(i,j) for i,j in mapping.items()]
    aligned.sort()
    pair_rows=[]; origin_a=[]; origin_b=[]
    for ia,ib in aligned:
        pair_rows.append({"position_A":ia+1,"position_B":ib+1,"base_A":sa[ia],"base_B":sb[ib],"identity":sa[ia]==sb[ib]})
        pa,pb=ha.helix.pairs[ia],hb.helix.pairs[ib]
        origin_a.append((pa.i.o+pa.j.o)/2); origin_b.append((pb.i.o+pb.j.o)/2)
    pair_map=pd.DataFrame(pair_rows)
    ta,tb=engine_tables_fn(ha,engine),engine_tables_fn(hb,engine)
    summaries=[]; position_tables={}
    for key in sorted(set(ta)&set(tb)):
        da,db=ta[key],tb[key]
        if not isinstance(da,pd.DataFrame) or not isinstance(db,pd.DataFrame): continue
        idcol="bp" if "bp" in da.columns and "bp" in db.columns else "level" if "level" in da.columns and "level" in db.columns else "step" if "step" in da.columns and "step" in db.columns else None
        if idcol is None: continue
        rows=[]
        from parameter_registry import PARAMETERS
        angular={(p.engine_columns[engine][0],p.engine_columns[engine][1]) for p in PARAMETERS
                 if engine in p.engine_columns and p.unit=="°" and p.status=="implemented"}
        strand_values=sorted(set(pd.to_numeric(da["strand"],errors="coerce").dropna().astype(int))) if "strand" in da.columns else [None]
        for ia,ib in aligned:
            if idcol in ("bp","level"):
                va,vb=ia+1,ib+1
            else:
                # A step exists only when both adjacent aligned A positions map
                # to consecutive positions in B in the same order.
                if ia+1 not in mapping or mapping[ia+1] != ib+1: continue
                va,vb=ia+1,ib+1
            for strand in strand_values:
                ra,rb=_row_index(da,idcol,va,strand),_row_index(db,idcol,vb,strand)
                if ra is None or rb is None: continue
                common=[c for c in da.columns if c in db.columns and c not in {idcol,"name","pair","base","strand"}
                        and pd.api.types.is_numeric_dtype(da[c]) and pd.api.types.is_numeric_dtype(db[c])]
                for col in common:
                    xa=pd.to_numeric(pd.Series([da.iloc[ra][col]]),errors="coerce").iloc[0]
                    xb=pd.to_numeric(pd.Series([db.iloc[rb][col]]),errors="coerce").iloc[0]
                    if pd.notna(xa) and pd.notna(xb):
                        delta=float(xb-xa)
                        if (key,col) in angular: delta=(delta+180.0)%360.0-180.0
                        row={"table":key,"parameter":col,"position_A":va,"position_B":vb,
                             "value_A":float(xa),"value_B":float(xb),"delta_B_minus_A":delta}
                        if strand is not None: row["strand"]=strand
                        rows.append(row)
        if rows:
            long=pd.DataFrame(rows); position_tables[key]=long
            for p,g in long.groupby("parameter"):
                d=g.delta_B_minus_A.to_numpy(float)
                summaries.append({"table":key,"parameter":p,"n_aligned":len(d),"mean_A":g.value_A.mean(),
                                  "mean_B":g.value_B.mean(),"mean_delta_B_minus_A":float(np.mean(d)),
                                  "MAE":float(np.mean(np.abs(d))),"RMSE":float(np.sqrt(np.mean(d*d)))})
    rmsd=_kabsch_rmsd(origin_a,origin_b)
    return {"alignment_A":aa,"alignment_B":ab,"alignment_score":score,"sequence_A":sa,"sequence_B":sb,
            "identity_fraction":float(pair_map.identity.mean()) if len(pair_map) else float("nan"),
            "aligned_positions":pair_map,"parameter_summary":pd.DataFrame(summaries),"position_tables":position_tables,
            "pair_origin_aligned_RMSD_A":rmsd,
            "note":"Sequence alignment is performed on the first strand of the detected helices. Step parameters are compared only where both adjacent aligned positions remain consecutive. Angular differences are wrapped to [-180, 180] degrees. Pair-origin RMSD is calculated after rigid-body Kabsch superposition; it is not an all-atom RMSD."}


# Heavy-atom base donor/acceptor templates. They support contact screening only;
# explicit hydrogen placement and angular validation are not inferred here.
_DONORS={"A":{"N6"},"G":{"N1","N2"},"C":{"N4"},"T":{"N3"},"U":{"N3"},"I":{"N1","N2"}}
_ACCEPTORS={"A":{"N1","N7"},"G":{"O6","N3","N7"},"C":{"O2","N3"},"T":{"O2","O4"},"U":{"O2","O4"},"I":{"O6","N3","N7"}}

_BASE_EDGE = {
    "A": {"WC": {"N1", "N6"}, "hoogsteen": {"N7", "N6"}, "sugar": {"N3", "C2"}},
    "G": {"WC": {"O6", "N1", "N2"}, "hoogsteen": {"O6", "N7"}, "sugar": {"N3", "C2"}},
    "C": {"WC": {"N3", "O2", "N4"}, "hoogsteen": {"N4", "C5", "C6"}, "sugar": {"O2"}},
    "T": {"WC": {"N3", "O4", "O2"}, "hoogsteen": {"O4", "C5", "C6"}, "sugar": {"O2"}},
    "U": {"WC": {"N3", "O4", "O2"}, "hoogsteen": {"O4", "C5", "C6"}, "sugar": {"O2"}},
    "I": {"WC": {"O6", "N1", "N2"}, "hoogsteen": {"O6", "N7"}, "sugar": {"N3", "C2"}},
}

def _edge_for_atom(base, atom):
    hits=[edge for edge, atoms in _BASE_EDGE.get(base, {}).items() if atom in atoms]
    return hits[0] if len(hits)==1 else ("ambiguous:"+"/".join(hits) if hits else "unassigned")

def _explicit_hbond_geometry(donor_res, donor_atom, acceptor_res, acceptor_atom):
    """Return D-H...A angle only when an explicit H is present and assignable."""
    dxyz=np.asarray(donor_res.atoms[donor_atom],float); axyz=np.asarray(acceptor_res.atoms[acceptor_atom],float)
    hydrogens=[(name,np.asarray(xyz,float)) for name,xyz in donor_res.atoms.items() if name.upper().startswith("H")]
    if not hydrogens: return None, "no_explicit_hydrogen"
    name,hxyz=min(hydrogens,key=lambda z:np.linalg.norm(z[1]-dxyz))
    dh=float(np.linalg.norm(hxyz-dxyz))
    if dh>1.35: return None, "hydrogen_not_assignable_to_donor"
    v1=dxyz-hxyz; v2=axyz-hxyz
    den=float(np.linalg.norm(v1)*np.linalg.norm(v2))
    if den==0: return None, "degenerate_geometry"
    angle=math.degrees(math.acos(float(np.clip(np.dot(v1,v2)/den,-1,1))))
    return (name,round(angle,2)), "explicit_DHA_angle"

_BASE_EXCLUDE={"P","OP1","OP2","O1P","O2P","O5'","C5'","C4'","O4'","C3'","O3'","C2'","O2'","C1'"}


def _base_atoms(res):
    return {k:np.asarray(v,float) for k,v in res.atoms.items() if k not in _BASE_EXCLUDE and not k.startswith("H")}

def _base_center(res):
    atoms=_base_atoms(res)
    if atoms: return np.mean(np.vstack(list(atoms.values())),axis=0)
    return np.asarray(res.o,float) if getattr(res,"o",None) is not None else None

def _residue_key(res):
    return f"{res.chain}:{res.resname}{res.resseq}{res.icode.strip()}"


def build_interaction_graph(helix, pair_cutoff=3.6, stack_min=3.0, stack_max=4.6, normal_angle=30.0):
    """Build a sparse candidate interaction graph for residues in a detected helix.

    Edges include detected base-pair assignments, base donor/acceptor heavy-atom
    contacts, and geometric stacking candidates. The function does not claim
    hydrogen-bond certainty or discover arbitrary non-helix partners.
    """
    residues=[]; seen=set()
    for pair in helix.pairs:
        for res in (pair.i,pair.j):
            k=id(res)
            if k not in seen: seen.add(k); residues.append(res)
    centers=[_base_center(r) for r in residues]
    nodes=[]
    for idx,res in enumerate(residues):
        nodes.append({"node":idx,"residue_id":_residue_key(res),"chain":res.chain,"resname":res.resname,
                      "base":res.base,"resseq":res.resseq,"icode":res.icode.strip(),
                      "x":float(centers[idx][0]),"y":float(centers[idx][1]),"z":float(centers[idx][2])})
    # Sparse spatial hash avoids a full all-pairs scan.
    cell=max(6.0,stack_max+1.0); bins=defaultdict(list)
    for i,c in enumerate(centers): bins[tuple(np.floor(c/cell).astype(int))].append(i)
    candidate=set()
    for key,ids in bins.items():
        for dx,dy,dz in ((x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1)):
            other=tuple(key[q]+(dx,dy,dz)[q] for q in range(3))
            for i in ids:
                for j in bins.get(other,[]):
                    if i<j: candidate.add((i,j))
    edges=[]; edge_seen=set()
    def add(i,j,kind,**extra):
        key=(min(i,j),max(i,j),kind,extra.get("atom_i",""),extra.get("atom_j",""))
        if key in edge_seen:return
        edge_seen.add(key); edges.append({"source":i,"target":j,"type":kind,**extra})
    # Existing base-pair assignments, labelled conservatively.
    for p in helix.pairs:
        i=next(k for k,r in enumerate(residues) if r is p.i); j=next(k for k,r in enumerate(residues) if r is p.j)
        bases=p.i.base+p.j.base
        typ="Watson-Crick candidate" if bases in {"AT","TA","AU","UA","GC","CG"} else "noncanonical/mismatch candidate"
        add(i,j,typ,evidence_source="existing_NASTr_pair_detector",base_pair=bases)
    # Candidate donor/acceptor heavy-atom contacts; no explicit H atoms assumed.
    contact_counts=defaultdict(int)
    for i,j in candidate:
        ri,rj=residues[i],residues[j]
        if np.linalg.norm(centers[i]-centers[j])>12.0: continue
        ai,aj=_base_atoms(ri),_base_atoms(rj)
        hits=[]
        for an,xyz in ai.items():
            for bn,xyz2 in aj.items():
                d=float(np.linalg.norm(xyz-xyz2))
                if d>pair_cutoff: continue
                if (an in _DONORS.get(ri.base,set()) and bn in _ACCEPTORS.get(rj.base,set())) or (bn in _DONORS.get(rj.base,set()) and an in _ACCEPTORS.get(ri.base,set())):
                    hits.append((an,bn,d))
        for an,bn,d in hits:
            # Determine the donor-to-acceptor orientation from the chemical templates.
            if an in _DONORS.get(ri.base,set()):
                donor_res,donor_atom,acceptor_res,acceptor_atom=ri,an,rj,bn
            else:
                donor_res,donor_atom,acceptor_res,acceptor_atom=rj,bn,ri,an
            hgeom,hstatus=_explicit_hbond_geometry(donor_res,donor_atom,acceptor_res,acceptor_atom)
            e1,e2=_edge_for_atom(ri.base,an),_edge_for_atom(rj.base,bn)
            if e1==e2 and e1 in {"WC","hoogsteen","sugar"}: interaction_class=e1
            elif "hoogsteen" in (e1,e2): interaction_class="hoogsteen_candidate"
            elif "sugar" in (e1,e2): interaction_class="sugar_edge_candidate"
            elif "WC" in (e1,e2): interaction_class="Watson-Crick_edge_candidate"
            else: interaction_class="edge_unassigned_candidate"
            add(i,j,"donor_acceptor_contact_candidate",atom_i=an,atom_j=bn,distance_A=round(d,3),
                donor_residue=_residue_key(donor_res),donor_atom=donor_atom,acceptor_residue=_residue_key(acceptor_res),
                acceptor_atom=acceptor_atom,edge_i=e1,edge_j=e2,interaction_class=interaction_class,
                hydrogen_atom=(hgeom[0] if hgeom else None),D_H_A_angle_deg=(hgeom[1] if hgeom else None),
                geometry_status=hstatus,evidence_source="base_atom_role_and_heavy_atom_distance_screen")
            contact_counts[(i,j)]+=1
        # Stacking candidate: near-parallel base planes and close base-centre separation.
        dist=float(np.linalg.norm(centers[i]-centers[j]))
        if stack_min<=dist<=stack_max and getattr(ri,"R",None) is not None and getattr(rj,"R",None) is not None:
            dot=float(np.clip(abs(np.dot(ri.R[:,2],rj.R[:,2])),-1,1)); ang=math.degrees(math.acos(dot))
            if ang<=normal_angle:
                add(i,j,"stacking_geometry_candidate",centroid_distance_A=round(dist,3),normal_angle_deg=round(ang,2),evidence_source="base_plane_geometry_screen")
    node_df=pd.DataFrame(nodes); edge_df=pd.DataFrame(edges)
    # Explicitly enumerate candidate triplets from interaction-connected triples.
    # A triplet remains provisional: full edge chemistry and geometric validation
    # are required before assigning a named base-triple motif.
    contact_pairs=set()
    for e in edges:
        if e["type"] in {"donor_acceptor_contact_candidate","Watson-Crick candidate","noncanonical/mismatch candidate"}:
            contact_pairs.add(tuple(sorted((e["source"],e["target"]))))
    triples=[]; triple_seen=set(); adj_contact=defaultdict(set)
    for i,j in contact_pairs: adj_contact[i].add(j); adj_contact[j].add(i)
    for center_node, neighbours in adj_contact.items():
        for a,b in combinations(sorted(neighbours),2):
            group=tuple(sorted((center_node,a,b)))
            if group in triple_seen: continue
            triple_seen.add(group)
            present=sum(tuple(sorted(x)) in contact_pairs for x in combinations(group,2))
            if present>=2:
                triples.append({"nodes":list(group),"residues":[nodes[k]["residue_id"] for k in group],
                                "supporting_interaction_edges":present,
                                "classification":"candidate base triplet; edge chemistry and geometry require validation"})
    # Build quartet candidates from pairs of observed G-G interaction edges. This
    # avoids an O(n^4) scan over all guanines in long helices.
    quartets=[]; guanines={k for k,r in enumerate(residues) if r.base=="G"}; g_edges=[e for e in contact_pairs if e[0] in guanines and e[1] in guanines]
    quartet_seen=set()
    for e1,e2 in combinations(g_edges,2):
        group=tuple(sorted(set(e1+e2)))
        if len(group)!=4 or group in quartet_seen: continue
        quartet_seen.add(group)
        present=sum(tuple(sorted(x)) in contact_pairs for x in combinations(group,2))
        if present<4: continue
        xyz=np.vstack([centers[k] for k in group]); _,sv,vt=np.linalg.svd(xyz-xyz.mean(axis=0),full_matrices=False)
        normal=vt[-1]; deviation=float(np.sqrt(np.mean(((xyz-xyz.mean(axis=0))@normal)**2)))
        if deviation<=1.0:
            quartets.append({"nodes":list(group),"residues":[nodes[k]["residue_id"] for k in group],
                             "supporting_interaction_edges":present,"plane_rms_deviation_A":round(deviation,3),
                             "classification":"candidate G-quartet; Hoogsteen topology and planarity require validation"})
    # Connected components larger than four are reported separately, not relabelled
    # as triples or quartets.
    adj=defaultdict(set)
    for i,j in contact_pairs: adj[i].add(j); adj[j].add(i)
    larger=[]; visited=set()
    for start_node in range(len(residues)):
        if start_node in visited or start_node not in adj: continue
        stack=[start_node]; visited.add(start_node); comp=[]
        while stack:
            u=stack.pop(); comp.append(u)
            for v in adj[u]:
                if v not in visited: visited.add(v); stack.append(v)
        if len(comp)>4: larger.append({"nodes":sorted(comp),"residues":[nodes[k]["residue_id"] for k in sorted(comp)],
                                       "classification":"larger candidate interaction component; requires validation"})
    return {"nodes":node_df,"edges":edge_df,"candidate_triples":pd.DataFrame(triples),"candidate_quartets":pd.DataFrame(quartets),"larger_candidate_associations":pd.DataFrame(larger),
            "summary":{"nodes":len(node_df),"edges":len(edge_df),"candidate_triples":len(triples),"candidate_quartets":len(quartets),"larger_candidate_associations":len(larger)},
            "limitations":["Graph is currently built from residues in a detected helix, not every nucleotide in the full structure.",
                           "Donor–acceptor contacts are screened using atom-role templates. D–H···A angles are reported only when explicit hydrogens can be assigned; protonation and tautomer states are not modelled.",
                           "Watson–Crick, Hoogsteen and sugar-edge labels are provisional atom-edge assignments, not a full Leontis–Westhof classification.",
                           "Triplets and G-quartets are geometry-supported candidates, not validated motif assignments; G-quartet topology and planarity require independent validation.",
                           "The current pair detector supplies initial base-pair edges and may not recover multiple partners for one nucleotide."]}
