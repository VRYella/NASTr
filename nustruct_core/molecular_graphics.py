"""NASTr molecular graphics backends.

The module deliberately separates molecular data preparation from renderers:
- Plotly: interactive browser-compatible atomistic point/bond view.
- PyVista/VTK: optional high-quality 3D mesh rendering.
- Matplotlib: publication-oriented static 2D/3D figures.
- RDKit: chemical component and ligand depiction from SMILES/Mol objects.
- svgwrite: editable vector coordinate-frame illustrations.

Bond inference is heuristic and is labelled as such. Explicit CONECT/chemical
component connectivity should be preferred whenever available.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import math
import numpy as np

ELEMENT_COLORS = {
    "H": "#E8E8E8", "C": "#777F89", "N": "#3267B2", "O": "#D94A45",
    "P": "#E59B32", "S": "#D8BD35", "F": "#55A66E", "CL": "#55A66E",
    "BR": "#8A5A3B", "I": "#8054A6", "MG": "#42A66C", "ZN": "#8D78B8",
    "FE": "#B66B43", "CA": "#65A6B8", "NA": "#7D87D8", "K": "#A76BC1",
}
COVALENT_RADII = {"H":.31,"C":.76,"N":.71,"O":.66,"P":1.07,"S":1.05,"F":.57,"CL":1.02,"BR":1.20,"I":1.39,"MG":1.41,"ZN":1.22,"FE":1.24,"CA":1.76,"NA":1.66,"K":2.03}
VDW_RADII = {"H":1.20,"C":1.70,"N":1.55,"O":1.52,"P":1.80,"S":1.80,"F":1.47,"CL":1.75,"BR":1.85,"I":1.98,"MG":1.73,"ZN":1.39,"FE":1.56,"CA":2.31,"NA":2.27,"K":2.75}


def _element(atom_name: str, explicit: str | None = None, residue_name: str | None = None) -> str:
    if explicit:
        e = ''.join(c for c in explicit.upper() if c.isalpha())
        if e: return e[:2] if e[:2] in ELEMENT_COLORS else e[:1]
    s = ''.join(c for c in atom_name.upper() if c.isalpha())
    if not s: return "C"
    rn=(residue_name or "").upper()
    # The parser strips PDB alignment spaces: protein atom CA is carbon-alpha,
    # not calcium. Infer unambiguous ions from their residue names instead.
    if rn in {"MG","ZN","FE","CA","NA","K","CL","BR","F","I"}: return rn
    if s[:2] in {"CL","BR"}: return s[:2]
    return s[0]


def extract_atoms(path: str, model: int = 1, include_hydrogen: bool = False):
    """Return atom records from the NASTr PDB/mmCIF parser, including non-DNA residues."""
    from .structure import read_structure
    residues = read_structure(path, model=model)
    # Preserve deposited element symbols when available. Atom-name inference is
    # only a fallback because e.g. protein CA is carbon-alpha, not calcium.
    element_by_atom = {}
    lower = str(path).lower()
    if lower.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")):
        tables = _mmcif_loops(path)
        cols, rows = tables.get("_atom_site", ([], []))
        ix = {c.split(".",1)[1]: k for k,c in enumerate(cols)}
        for row in rows:
            try: row_model = int(_cif_value(row,ix,"pdbx_PDB_model_num",default="1"))
            except ValueError: row_model = 1
            if row_model != int(model): continue
            chain = _cif_value(row,ix,"auth_asym_id","label_asym_id",default=" ")
            seq = _cif_value(row,ix,"auth_seq_id","label_seq_id",default="0")
            ins = _cif_value(row,ix,"pdbx_PDB_ins_code",default=" ")
            comp = _cif_value(row,ix,"auth_comp_id","label_comp_id")
            atom = _cif_value(row,ix,"auth_atom_id","label_atom_id").replace("*", "'")
            element = _cif_value(row,ix,"type_symbol")
            element_by_atom[(chain,seq,ins,comp,atom)] = element
    else:
        from .structure import _open_text
        with _open_text(path) as fh:
            active_model, model_seen = 1, False
            for line in fh:
                if line.startswith("MODEL"):
                    model_seen = True
                    try: active_model = int(line[10:14])
                    except ValueError: active_model += 1
                    continue
                if line.startswith("ENDMDL"): continue
                if line[:6] not in ("ATOM  ", "HETATM") or (model_seen and active_model != int(model)): continue
                key=(line[21].strip(),str(int(line[22:26])),line[26].strip(),line[17:20].strip(),line[12:16].strip().replace("*", "'"))
                element_by_atom[key]=line[76:78].strip()
    records=[]
    for ri,res in enumerate(residues):
        for atom_name, xyz in res.atoms.items():
            key=(res.chain.strip(),str(res.resseq),res.icode.strip(),res.resname.strip(),atom_name.strip())
            el=_element(atom_name, explicit=element_by_atom.get(key), residue_name=res.resname)
            if el == "H" and not include_hydrogen: continue
            records.append({"xyz":np.asarray(xyz,float),"element":el,"atom":atom_name,
                "resname":res.resname,"chain":res.chain,"resseq":res.resseq,"icode":res.icode,
                "residue_index":ri,"residue_label":f"{res.chain}:{res.resname}{res.resseq}{res.icode.strip()}"})
    if not records: raise ValueError("No atoms were found in the selected structure model")
    return records


def infer_covalent_bonds(records, tolerance: float = .35, max_distance: float = 2.25):
    """Infer candidate covalent bonds from distance and covalent radii.

    This is a visualization fallback, not a chemically authoritative bond model.
    It excludes cross-chain and non-covalent metal contacts and limits candidates
    to atoms in the same residue or immediately adjacent residues in one chain.
    """
    if len(records)<2: return [], "No candidate bonds"
    xyz=np.vstack([r["xyz"] for r in records]); pairs=[]
    try:
        from scipy.spatial import cKDTree
        candidates=cKDTree(xyz).query_pairs(max_distance, output_type="set")
    except Exception:
        if len(records)>5000: return [], "Bond inference skipped: scipy unavailable for large structure"
        candidates={(i,j) for i in range(len(records)) for j in range(i+1,len(records)) if np.linalg.norm(xyz[i]-xyz[j])<=max_distance}
    metals={"MG","ZN","FE","CA","NA","K"}
    for i,j in candidates:
        a,b=records[i],records[j]
        if a["chain"]!=b["chain"]: continue
        if a["element"] in metals or b["element"] in metals: continue
        if abs(a["residue_index"]-b["residue_index"])>1: continue
        d=float(np.linalg.norm(xyz[i]-xyz[j]))
        cutoff=COVALENT_RADII.get(a["element"],.77)+COVALENT_RADII.get(b["element"],.77)+tolerance
        if .45<d<=min(cutoff,max_distance): pairs.append((i,j,d))
    return sorted(pairs), "Heuristic distance/radius bond inference; validate connectivity before chemical interpretation"



# Explicit standard nucleotide connectivity. These templates cover the common
# phosphodiester backbone and canonical base rings; they do not replace CCD
# chemistry for modified nucleotides or arbitrary ligands.
_NUCLEOTIDE_BONDS = [
    ("P", "OP1"), ("P", "OP2"), ("P", "O5'"), ("O5'", "C5'"),
    ("C5'", "C4'"), ("C4'", "O4'"), ("C4'", "C3'"),
    ("C3'", "O3'"), ("C3'", "C2'"), ("C2'", "O2'"),
    ("C2'", "C1'"), ("C1'", "O4'"),
]
_BASE_BONDS = {
    "A": [("N9","C8"),("C8","N7"),("N7","C5"),("C5","C6"),("C6","N1"),("N1","C2"),("C2","N3"),("N3","C4"),("C4","C5"),("C4","N9"),("C6","N6")],
    "G": [("N9","C8"),("C8","N7"),("N7","C5"),("C5","C6"),("C6","N1"),("N1","C2"),("C2","N3"),("N3","C4"),("C4","C5"),("C4","N9"),("C6","O6"),("C2","N2")],
    "C": [("N1","C2"),("C2","N3"),("N3","C4"),("C4","C5"),("C5","C6"),("C6","N1"),("C2","O2"),("C4","N4")],
    "T": [("N1","C2"),("C2","N3"),("N3","C4"),("C4","C5"),("C5","C6"),("C6","N1"),("C2","O2"),("C4","O4"),("C5","C7")],
    "U": [("N1","C2"),("C2","N3"),("N3","C4"),("C4","C5"),("C5","C6"),("C6","N1"),("C2","O2"),("C4","O4")],
}
_PROTEIN_BONDS = [("N","CA"),("CA","C"),("C","O"),("CA","CB")]

def _pdb_serial_bonds(path, records, model=1):
    """Resolve PDB CONECT serials to atom indices; return [] when absent."""
    serial_to_index = {}
    conect = []
    active_model, model_seen = 1, False
    with open(path, "rt", errors="replace") as fh:
        for line in fh:
            rec=line[:6]
            if rec.startswith("MODEL"):
                model_seen=True
                try: active_model=int(line[10:14])
                except ValueError: active_model += 1
                continue
            if rec.startswith("ENDMDL"):
                # CONECT records are commonly placed after ENDMDL; keep scanning.
                continue
            if rec in ("ATOM  ","HETATM") and (not model_seen or active_model == model):
                try: serial=int(line[6:11])
                except ValueError: continue
                key=(line[21].strip(),int(line[22:26]),line[26].strip(),line[17:20].strip(),line[12:16].strip().replace("*","'"))
                serial_to_index[serial]=key
            elif rec.startswith("CONECT") and (not model_seen or active_model == model):
                vals=[]
                for k in range(6,len(line),5):
                    try: vals.append(int(line[k:k+5]))
                    except ValueError: pass
                if len(vals)>1:
                    conect.extend((vals[0],v) for v in vals[1:])
    if not conect: return []
    lookup={}
    for i,a in enumerate(records):
        key=(a["chain"].strip(),int(a["resseq"]),a["icode"].strip(),a["resname"].strip(),a["atom"].strip())
        lookup[key]=i
    out=set()
    for sa,sb in conect:
        ka,kb=serial_to_index.get(sa),serial_to_index.get(sb)
        if ka in lookup and kb in lookup and lookup[ka]!=lookup[kb]: out.add(tuple(sorted((lookup[ka],lookup[kb]))))
    return sorted(out)


def _mmcif_loops(path):
    """Read simple mmCIF loop tables as {category: (columns, rows)}.

    Supports ordinary one-line loop rows used by _struct_conn and
    _chem_comp_bond. Semicolon-delimited text fields are not needed here.
    """
    from .structure import _cif_tokens, _open_text
    with _open_text(path) as fh:
        lines = fh.readlines()
    tables = {}
    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        columns = []
        while i < len(lines) and lines[i].strip().startswith("_"):
            columns.append(lines[i].strip().split()[0])
            i += 1
        if not columns:
            continue
        tokens = []
        while i < len(lines):
            st = lines[i].strip()
            if not st or st.startswith("#"):
                i += 1
                if st.startswith("#"):
                    break
                continue
            if st.startswith(("loop_", "data_", "_", "save_")):
                break
            tokens.extend(_cif_tokens(lines[i]))
            i += 1
        ncol = len(columns)
        rows = [tokens[k:k+ncol] for k in range(0, len(tokens)-ncol+1, ncol)]
        category = columns[0].split(".", 1)[0]
        tables[category] = (columns, rows)
    return tables


def _cif_value(row, col_index, *names, default=""):
    for name in names:
        idx = col_index.get(name)
        if idx is not None and idx < len(row) and row[idx] not in ("?", "."):
            return row[idx]
    return default


def mmcif_chemical_connectivity(path, records, model=1):
    """Extract explicit mmCIF _struct_conn and embedded _chem_comp_bond links.

    Returns dictionaries with atom indices, distance, bond order, and provenance.
    Only covalent/disulfide _struct_conn records are accepted as covalent bonds.
    """
    tables = _mmcif_loops(path)
    lookup = {}
    for i, a in enumerate(records):
        lookup[(str(a["chain"]).strip(), str(a["resseq"]), str(a["icode"]).strip(),
                str(a["resname"]).strip(), str(a["atom"]).strip())] = i
    out = {}
    cols, rows = tables.get("_struct_conn", ([], []))
    ix = {c.split(".",1)[1]: k for k,c in enumerate(cols)}
    for row in rows:
        ctype = _cif_value(row, ix, "conn_type_id").lower()
        if ctype not in {"covale", "disulf", "modres"}:
            continue
        m = _cif_value(row, ix, "pdbx_PDB_model_num", default="1")
        try:
            if int(m) != int(model):
                continue
        except ValueError:
            pass
        ends=[]
        for n in (1,2):
            chain=_cif_value(row,ix,f"ptnr{n}_auth_asym_id",f"ptnr{n}_label_asym_id")
            seq=_cif_value(row,ix,f"ptnr{n}_auth_seq_id",f"ptnr{n}_label_seq_id")
            comp=_cif_value(row,ix,f"ptnr{n}_auth_comp_id",f"ptnr{n}_label_comp_id")
            atom=_cif_value(row,ix,f"ptnr{n}_auth_atom_id",f"ptnr{n}_label_atom_id").replace("*", "'")
            ins=_cif_value(row,ix,f"pdbx_ptnr{n}_PDB_ins_code",default="")
            ends.append(lookup.get((chain.strip(),seq.strip(),ins.strip(),comp.strip(),atom.strip())))
        if None not in ends and ends[0] != ends[1]:
            i,j=sorted(ends); d=float(np.linalg.norm(records[i]["xyz"]-records[j]["xyz"]))
            out[(i,j)]={"i":i,"j":j,"distance":d,"order":"unknown","source":"mmCIF _struct_conn"}
    # Some deposited CIFs embed component bond dictionaries. Apply only to
    # matching component IDs; never infer ligand bonds from distance.
    cols, rows = tables.get("_chem_comp_bond", ([], []))
    ix = {c.split(".",1)[1]: k for k,c in enumerate(cols)}
    by_res=defaultdict(dict)
    for i,a in enumerate(records):
        key=(a["chain"],str(a["resseq"]),a["icode"],a["resname"])
        by_res[key][a["atom"]]=i
    for key, atoms in by_res.items():
        comp=key[3]
        for row in rows:
            if _cif_value(row,ix,"comp_id") != comp: continue
            a1=_cif_value(row,ix,"atom_id_1").replace("*", "'")
            a2=_cif_value(row,ix,"atom_id_2").replace("*", "'")
            if a1 not in atoms or a2 not in atoms: continue
            i,j=sorted((atoms[a1],atoms[a2]))
            order=_cif_value(row,ix,"value_order",default="unknown")
            d=float(np.linalg.norm(records[i]["xyz"]-records[j]["xyz"]))
            out.setdefault((i,j),{"i":i,"j":j,"distance":d,"order":order,"source":"mmCIF _chem_comp_bond"})
    return list(out.values())

def chemically_aware_bonds(path, records, model=1):
    """Return bonds with provenance: explicit PDB CONECT plus conservative templates.

    Standard nucleotide and protein covalent templates are applied only within
    residues; peptide and phosphodiester inter-residue links are added between
    sequential records in the same chain. Unknown ligands remain unbonded unless
    explicit CONECT records are available.
    """
    if str(path).lower().endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")):
        explicit = mmcif_chemical_connectivity(path, records, model=model)
        result = [(b["i"], b["j"], b["distance"], f'{b["source"]} [{b["order"]}]') for b in explicit]
    else:
        result = []
    index={}
    for i,a in enumerate(records):
        key=(a["chain"],a["resseq"],a["icode"],a["resname"])
        index.setdefault(key,{})[a["atom"]]=i
    bonds={}
    for i,j,d,src in result: bonds[(i,j)]=(d,src)
    for i,j in _pdb_serial_bonds(path,records,model): bonds[(i,j)]=(float(np.linalg.norm(records[i]["xyz"]-records[j]["xyz"])),"PDB CONECT")
    ordered=[]
    for key,atoms in index.items():
        rname=key[3].upper()
        if rname in {"A","DA","ADE","G","DG","GUA","C","DC","CYT","T","DT","THY","U","DU","URA"}:
            base = "A" if rname in {"A","DA","ADE"} else "G" if rname in {"G","DG","GUA"} else "C" if rname in {"C","DC","CYT"} else "T" if rname in {"T","DT","THY"} else "U"
            templates=_NUCLEOTIDE_BONDS+_BASE_BONDS[base]
        elif "N" in atoms and "CA" in atoms and "C" in atoms:
            templates=_PROTEIN_BONDS
        else: templates=[]
        for a,b in templates:
            if a in atoms and b in atoms:
                i,j=sorted((atoms[a],atoms[b])); bonds.setdefault((i,j),(float(np.linalg.norm(records[i]["xyz"]-records[j]["xyz"])),"standard residue template"))
        ordered.append((key,atoms))
    # Inter-residue links are conservative: O3'–P for nucleic acids and C–N for proteins.
    by_chain=defaultdict(list)
    for key,atoms in ordered: by_chain[key[0]].append((key,atoms))
    for chain,items in by_chain.items():
        items.sort(key=lambda x:(x[0][1],x[0][2]))
        for (_,a),(_,b) in zip(items,items[1:]):
            for aa,bb in (("O3'","P"),("C","N")):
                if aa in a and bb in b:
                    i,j=sorted((a[aa],b[bb])); bonds.setdefault((i,j),(float(np.linalg.norm(records[i]["xyz"]-records[j]["xyz"])),"sequential-residue template"))
    return [(i,j,d,src) for (i,j),(d,src) in sorted(bonds.items())]

def nucleotide_ring_edges(records):
    """Return atom-index edges for purine/pyrimidine ring drawings."""
    by_res=defaultdict(dict)
    for i,a in enumerate(records): by_res[(a["chain"],a["resseq"],a["icode"],a["resname"])][a["atom"]]=i
    edges=[]
    for key,atoms in by_res.items():
        rn=key[3].upper(); base="A" if rn in {"A","DA","ADE"} else "G" if rn in {"G","DG","GUA"} else "C" if rn in {"C","DC","CYT"} else "T" if rn in {"T","DT","THY"} else "U" if rn in {"U","DU","URA"} else None
        if base is None: continue
        for a,b in _BASE_BONDS[base]:
            if a in atoms and b in atoms: edges.append((atoms[a],atoms[b],key))
    return edges

def plotly_atomistic_view(path: str, model: int = 1, include_hydrogen: bool = False,
                          show_bonds: bool = True, show_backbone: bool = True, selected_residue: str | None = None, show_base_rings: bool = True):
    """Browser-compatible atomistic 3D view with element-coded atoms and candidate bonds."""
    import plotly.graph_objects as go
    records=extract_atoms(path,model,include_hydrogen)
    if len(records)>30000: raise ValueError(f"Atomistic view limited to 30,000 displayed atoms (found {len(records)}); hide hydrogens or use a reduced model.")
    fig=go.Figure(); groups=defaultdict(list)
    for i,r in enumerate(records): groups[r["element"]].append((i,r))
    for el,items in sorted(groups.items()):
        xyz=np.vstack([r["xyz"] for _,r in items]); color=ELEMENT_COLORS.get(el,"#A0A0A0")
        hover=[f'{r["residue_label"]}<br>{r["atom"]} · {el}<br>({r["xyz"][0]:.3f}, {r["xyz"][1]:.3f}, {r["xyz"][2]:.3f}) Å' for _,r in items]
        fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode="markers",name=el,
            marker=dict(size=[7 if selected_residue and r["residue_label"]==selected_residue else (4 if el not in ("P","S","ZN","MG") else 5) for _,r in items],color=["#F0A020" if selected_residue and r["residue_label"]==selected_residue else color for _,r in items],opacity=.96),text=hover,hovertemplate="%{text}<extra></extra>"))
    warning=""
    if show_bonds:
        bonds=chemically_aware_bonds(path,records,model=model)
        warning=("Bond sources: explicit PDB CONECT where available; conservative standard-residue templates otherwise. Unknown ligand connectivity is not inferred." if bonds else "No explicit or supported template bonds found.")
        if bonds:
            xx=[];yy=[];zz=[]
            for i,j,_,_src in bonds:
                for k in (i,j): xx.append(records[k]["xyz"][0]); yy.append(records[k]["xyz"][1]); zz.append(records[k]["xyz"][2])
                xx.append(None);yy.append(None);zz.append(None)
            fig.add_trace(go.Scatter3d(x=xx,y=yy,z=zz,mode="lines",name="Covalent connectivity",line=dict(color="#AAB2BD",width=2),hoverinfo="skip"))
    if show_base_rings:
        edges=nucleotide_ring_edges(records)
        if edges:
            xx=[];yy=[];zz=[]
            for i,j,_key in edges:
                for k in (i,j): xx.append(records[k]["xyz"][0]);yy.append(records[k]["xyz"][1]);zz.append(records[k]["xyz"][2])
                xx.append(None);yy.append(None);zz.append(None)
            fig.add_trace(go.Scatter3d(x=xx,y=yy,z=zz,mode="lines",name="Nucleobase ring bonds",line=dict(color="#43566D",width=4),hoverinfo="skip"))
    if show_backbone:
        # Connect consecutive P atoms within each chain as a visual backbone guide.
        by_chain=defaultdict(list)
        for r in records:
            if r["atom"] in ("P","C1'"): by_chain[(r["chain"],r["atom"])].append(r)
        for (chain,atom),items in by_chain.items():
            items.sort(key=lambda r:(r["residue_index"],r["resseq"],r["icode"]))
            if len(items)<2: continue
            xyz=np.vstack([r["xyz"] for r in items]); fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode="lines",name=f"{chain or 'blank'} {atom} trace",line=dict(width=4,color="#E59B32" if atom=="P" else "#526B8A"),hoverinfo="skip"))
    fig.update_layout(template="plotly_white",height=680,margin=dict(l=0,r=0,t=48,b=0),title="NASTr atomistic molecular view",
        scene=dict(xaxis_title="X (Å)",yaxis_title="Y (Å)",zaxis_title="Z (Å)",aspectmode="data",bgcolor="white"),legend=dict(orientation="h",y=1.02))
    fig.update_layout(meta={"atom_count":len(records),"bond_warning":warning})
    return fig, {"atom_count":len(records),"candidate_bond_count":len(bonds) if show_bonds else 0,"bond_warning":warning,"connectivity_sources":sorted({b[3] for b in bonds}) if show_bonds else [],"base_ring_edges":len(nucleotide_ring_edges(records)) if show_base_rings else 0}


def pyvista_scene(path: str, model: int = 1, include_hydrogen: bool = False,
                  show_bonds: bool = True, atom_scale: float = .28):
    """Build a PyVista Plotter with element-coded atom spheres and candidate bonds.

    PyVista/VTK are optional runtime dependencies. The caller owns rendering and
    closing the returned plotter. Off-screen rendering may require an EGL/OSMesa
    capable VTK build on headless servers.
    """
    try: import pyvista as pv
    except ImportError as exc: raise ImportError("PyVista backend unavailable. Install requirements-visualization.txt") from exc
    records=extract_atoms(path,model,include_hydrogen)
    if len(records)>50000: raise ValueError("PyVista scene limited to 50,000 atoms; use a chain/residue subset")
    plotter=pv.Plotter(window_size=(1500,1050),off_screen=True)
    grouped=defaultdict(list)
    for r in records: grouped[r["element"]].append(r["xyz"])
    for el,coords in grouped.items():
        pts=pv.PolyData(np.vstack(coords)); sphere=pv.Sphere(radius=VDW_RADII.get(el,1.65)*atom_scale,theta_resolution=12,phi_resolution=12)
        mesh=pts.glyph(geom=sphere,scale=False)
        plotter.add_mesh(mesh,color=ELEMENT_COLORS.get(el,"#A0A0A0"),smooth_shading=True,show_scalar_bar=False)
    warning=""
    if show_bonds:
        bonds=chemically_aware_bonds(path,records,model=model)
        warning="Explicit PDB CONECT plus conservative standard-residue templates; unknown ligand bonds are not guessed."
        if bonds:
            segments=np.array([[*records[i]["xyz"],*records[j]["xyz"]] for i,j,_,_ in bonds])
            points=segments.reshape(-1,3); lines=np.c_[np.full(len(bonds),2),np.arange(0,2*len(bonds),2),np.arange(1,2*len(bonds),2)].astype(np.int64).ravel()
            poly=pv.PolyData(points); poly.lines=lines
            plotter.add_mesh(poly.tube(radius=.075),color="#B8C0CA",smooth_shading=True)
    plotter.add_axes(); plotter.show_bounds(grid="front",location="outer",xlabel="X (Å)",ylabel="Y (Å)",zlabel="Z (Å)")
    plotter.background_color="white"; plotter.add_text(f"NASTr · {len(records)} atoms",font_size=12,color="#233044")
    return plotter,{"atom_count":len(records),"candidate_bond_count":len(bonds) if show_bonds else 0,"bond_warning":warning}


def matplotlib_parameter_figure(df, x, y, title=None, ylabel=None, figsize=(8.2,4.6), dpi=300):
    """Publication-oriented parameter profile; returns a Figure without showing it."""
    import matplotlib.pyplot as plt
    if x not in df or y not in df: raise KeyError(f"Missing columns: {x!r}, {y!r}")
    fig,ax=plt.subplots(figsize=figsize,dpi=dpi,constrained_layout=True)
    ax.plot(df[x],df[y],marker="o",markersize=3.5,linewidth=1.7,color="#1D607A")
    ax.set_xlabel(x); ax.set_ylabel(ylabel or y); ax.set_title(title or y,loc="left",weight="semibold")
    ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=.22,linewidth=.6)
    return fig


def rdkit_molecule_svg(smiles: str, legend: str = "", width: int = 520, height: int = 360):
    """Generate a 2D chemical-component depiction from SMILES using RDKit."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem.Draw import rdMolDraw2D
    except ImportError as exc: raise ImportError("RDKit backend unavailable. Install requirements-visualization.txt") from exc
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: raise ValueError("RDKit could not parse the supplied SMILES")
    rdDepictor.Compute2DCoords(mol)
    drawer=rdMolDraw2D.MolDraw2DSVG(int(width),int(height)); opts=drawer.drawOptions(); opts.addStereoAnnotation=True
    drawer.DrawMolecule(mol,legend=legend); drawer.FinishDrawing()
    svg=drawer.GetDrawingText()
    insert_at=svg.find(">", svg.find("<svg"))+1
    return svg[:insert_at]+f"<title>{legend or 'Molecule'}</title>"+svg[insert_at:]


def write_frame_svg(frame, output_path: str | Path, axis_length: float = 60.0, title: str = "Reference frame"):
    """Write a clean editable SVG illustration of an orthonormal Frame3D."""
    import svgwrite
    from .frames import Frame3D
    if not isinstance(frame,Frame3D): raise TypeError("write_frame_svg requires a validated Frame3D")
    dwg=svgwrite.Drawing(str(output_path),size=("640px","480px"),viewBox="0 0 640 480")
    dwg.add(dwg.rect(insert=(0,0),size=(640,480),fill="white")); dwg.add(dwg.text(title,insert=(28,38),font_size=20,font_family="Arial",fill="#172B4D"))
    # Orthographic projection of 3D axes, with a mild oblique projection for depth.
    origin=np.array([300.,265.]); proj=np.array([[1.,-.42,.45],[.28,-.78,-.65]])
    colors=["#D64545","#23945C","#2867B2"]; labels=["x","y","z"]
    dwg.add(dwg.circle(center=tuple(origin),r=5,fill="#172B4D"))
    for i,(axis,color,label) in enumerate(zip((frame.x,frame.y,frame.z),colors,labels)):
        v=proj@axis; v=v/(np.linalg.norm(v)+1e-12)*axis_length
        end=origin+v
        dwg.add(dwg.line(start=tuple(origin),end=tuple(end),stroke=color,stroke_width=4,stroke_linecap="round"))
        dwg.add(dwg.circle(center=tuple(end),r=4,fill=color)); dwg.add(dwg.text(label,insert=(end[0]+8,end[1]-8),font_size=17,font_family="Arial",fill=color))
    dwg.add(dwg.text(f"Origin: ({frame.origin[0]:.3f}, {frame.origin[1]:.3f}, {frame.origin[2]:.3f}) Å",insert=(28,430),font_size=13,font_family="Arial",fill="#334155"))
    dwg.save(); return str(output_path)


def frame_svg_string(frame, axis_length: float = 60.0, title: str = "Reference frame"):
    """Return an SVG string for an orthonormal reference frame."""
    import svgwrite
    from .frames import Frame3D
    if not isinstance(frame, Frame3D): raise TypeError("frame_svg_string requires a validated Frame3D")
    dwg=svgwrite.Drawing(size=("640px","480px"),viewBox="0 0 640 480")
    dwg.add(dwg.rect(insert=(0,0),size=(640,480),fill="white"))
    dwg.add(dwg.text(title,insert=(28,38),font_size=20,font_family="Arial",fill="#172B4D"))
    origin=np.array([300.,265.]); proj=np.array([[1.,-.42,.45],[.28,-.78,-.65]])
    for axis,color,label in zip((frame.x,frame.y,frame.z),("#D64545","#23945C","#2867B2"),("x","y","z")):
        v=proj@axis; v=v/(np.linalg.norm(v)+1e-12)*axis_length; end=origin+v
        dwg.add(dwg.line(start=tuple(origin),end=tuple(end),stroke=color,stroke_width=4,stroke_linecap="round"))
        dwg.add(dwg.circle(center=tuple(end),r=4,fill=color)); dwg.add(dwg.text(label,insert=(end[0]+8,end[1]-8),font_size=17,font_family="Arial",fill=color))
    dwg.add(dwg.circle(center=tuple(origin),r=5,fill="#172B4D"))
    dwg.add(dwg.text(f"Origin: ({frame.origin[0]:.3f}, {frame.origin[1]:.3f}, {frame.origin[2]:.3f}) Å",insert=(28,430),font_size=13,font_family="Arial",fill="#334155"))
    return dwg.tostring()


def vtk_scene_image(path: str, model: int = 1, include_hydrogen: bool = False,
                    show_bonds: bool = True, width: int = 1500, height: int = 1050):
    """Render an atomistic scene directly with VTK when PyVista is unavailable.

    Returns an RGB numpy image and metadata. This uses VTK's native glyph and
    tube pipelines; off-screen rendering depends on the VTK build's graphics
    backend (EGL/OSMesa on headless systems).
    """
    try:
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy
    except ImportError as exc: raise ImportError("VTK backend unavailable. Install requirements-visualization.txt") from exc
    records=extract_atoms(path,model,include_hydrogen)
    if len(records)>50000: raise ValueError("VTK scene limited to 50,000 atoms; use a chain/residue subset")
    renderer=vtk.vtkRenderer(); renderer.SetBackground(1.,1.,1.)
    window=vtk.vtkRenderWindow(); window.SetOffScreenRendering(1); window.SetSize(int(width),int(height)); window.AddRenderer(renderer)
    grouped=defaultdict(list)
    for r in records: grouped[r["element"]].append(r["xyz"])
    for el,coords in grouped.items():
        points=vtk.vtkPoints()
        for xyz in coords: points.InsertNextPoint(*map(float,xyz))
        poly=vtk.vtkPolyData(); poly.SetPoints(points)
        sphere=vtk.vtkSphereSource(); sphere.SetRadius(VDW_RADII.get(el,1.65)*.28); sphere.SetThetaResolution(12); sphere.SetPhiResolution(12)
        glyph=vtk.vtkGlyph3D(); glyph.SetInputData(poly); glyph.SetSourceConnection(sphere.GetOutputPort()); glyph.ScalingOff(); glyph.Update()
        mapper=vtk.vtkPolyDataMapper(); mapper.SetInputConnection(glyph.GetOutputPort())
        actor=vtk.vtkActor(); actor.SetMapper(mapper)
        color=ELEMENT_COLORS.get(el,"#A0A0A0").lstrip("#"); rgb=[int(color[i:i+2],16)/255 for i in (0,2,4)]
        actor.GetProperty().SetColor(*rgb); actor.GetProperty().SetSpecular(.25); actor.GetProperty().SetSpecularPower(18)
        renderer.AddActor(actor)
    warning=""
    if show_bonds:
        bonds=chemically_aware_bonds(path,records,model=model)
        warning="Explicit PDB CONECT plus conservative standard-residue templates; unknown ligand bonds are not guessed."
        points=vtk.vtkPoints(); lines=vtk.vtkCellArray()
        for i,j,_,_ in bonds:
            ids=[points.InsertNextPoint(*map(float,records[i]["xyz"])),points.InsertNextPoint(*map(float,records[j]["xyz"]))]
            line=vtk.vtkLine(); line.GetPointIds().SetId(0,ids[0]); line.GetPointIds().SetId(1,ids[1]); lines.InsertNextCell(line)
        if bonds:
            poly=vtk.vtkPolyData(); poly.SetPoints(points); poly.SetLines(lines)
            tube=vtk.vtkTubeFilter(); tube.SetInputData(poly); tube.SetRadius(.075); tube.SetNumberOfSides(8); tube.CappingOn()
            mapper=vtk.vtkPolyDataMapper(); mapper.SetInputConnection(tube.GetOutputPort())
            actor=vtk.vtkActor(); actor.SetMapper(mapper); actor.GetProperty().SetColor(.68,.72,.77); renderer.AddActor(actor)
    # Fit the camera to molecular bounds; do not add a world-origin axes actor,
    # which can distort framing when the molecule is far from (0,0,0).
    bounds=renderer.ComputeVisiblePropBounds()
    center=((bounds[0]+bounds[1])/2,(bounds[2]+bounds[3])/2,(bounds[4]+bounds[5])/2)
    span=max(bounds[1]-bounds[0],bounds[3]-bounds[2],bounds[5]-bounds[4],1.0)
    camera=renderer.GetActiveCamera(); camera.SetFocalPoint(*center)
    camera.SetPosition(center[0]+.12*span,center[1]+.08*span,center[2]+2.8*span)
    camera.SetViewUp(0,1,0); renderer.ResetCameraClippingRange()
    title=vtk.vtkTextActor(); title.SetInput(f"NASTr · {len(records):,} atoms · VTK")
    title.GetTextProperty().SetFontSize(22); title.GetTextProperty().SetColor(.12,.18,.25)
    title.SetDisplayPosition(24,int(height)-42); renderer.AddViewProp(title)
    window.Render()
    capture=vtk.vtkWindowToImageFilter(); capture.SetInput(window); capture.SetInputBufferTypeToRGB(); capture.ReadFrontBufferOff(); capture.Update()
    image_data=capture.GetOutput(); dims=image_data.GetDimensions(); scalars=vtk_to_numpy(image_data.GetPointData().GetScalars())
    image=scalars.reshape(dims[1],dims[0],3)[::-1].copy()
    window.Finalize()
    return image,{"atom_count":len(records),"candidate_bond_count":len(bonds) if show_bonds else 0,"bond_warning":warning,"backend":"VTK"}

# DNA-specific chemical annotations. These are deliberately conservative: a
# short donor/acceptor distance is reported as a candidate contact, not a
# validated hydrogen bond unless an explicit hydrogen and angular criterion
# are available.
_DNA_BASE_ALIASES = {
    "A": "A", "DA": "A", "ADE": "A",
    "G": "G", "DG": "G", "GUA": "G",
    "C": "C", "DC": "C", "CYT": "C",
    "T": "T", "DT": "T", "THY": "T",
    "U": "U", "DU": "U", "URA": "U",
}
_DNA_DONORS = {"A": {"N6"}, "G": {"N1", "N2"}, "C": {"N4"}, "T": {"N3"}, "U": {"N3"}}
_DNA_ACCEPTORS = {"A": {"N1", "N3", "N7"}, "G": {"O6", "N3", "N7"},
                  "C": {"O2", "N3"}, "T": {"O2", "O4"}, "U": {"O2", "O4"}}


def dna_residue_geometry(records, plane_rms_max_A=0.35):
    """Return canonical nucleotide ring geometry and fitted base planes.

    Plane normal is the least-squares SVD normal of available ring atoms.
    A plane is marked valid only with >=3 non-collinear ring atoms and a
    finite RMS residual <= plane_rms_max_A. No base pairing is inferred here.
    """
    by_res = defaultdict(dict)
    for i, atom in enumerate(records):
        key = (atom["chain"], atom["resseq"], atom["icode"], atom["resname"])
        by_res[key][atom["atom"].strip()] = (i, np.asarray(atom["xyz"], float))
    ring_order = {
        "A": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"],
        "G": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"],
        "C": ["N1", "C2", "N3", "C4", "C5", "C6"],
        "T": ["N1", "C2", "N3", "C4", "C5", "C6"],
        "U": ["N1", "C2", "N3", "C4", "C5", "C6"],
    }
    out = []
    for key, atoms in by_res.items():
        base = _DNA_BASE_ALIASES.get(key[3].upper())
        if base is None:
            continue
        names = [n for n in ring_order[base] if n in atoms]
        if len(names) < 3:
            continue
        xyz = np.vstack([atoms[n][1] for n in names])
        center = xyz.mean(axis=0)
        _u, singular, vt = np.linalg.svd(xyz-center, full_matrices=False)
        normal = vt[-1]
        # Deterministic normal sign: orient against the glycosidic-to-ring
        # centroid vector only for reproducible display, not chirality inference.
        glyco = "N9" if base in {"A", "G"} else "N1"
        if glyco in atoms and np.dot(normal, center-atoms[glyco][1]) < 0:
            normal = -normal
        residual = (xyz-center) @ normal
        rms = float(np.sqrt(np.mean(residual**2)))
        rank_ok = len(singular) >= 2 and singular[1] > 1e-7
        out.append({
            "key": key, "label": f"{key[0]}:{key[3]}{key[1]}{key[2]}".strip(),
            "base": base, "atom_indices": [atoms[n][0] for n in names],
            "ring_names": names, "ring_xyz": xyz, "center": center,
            "normal": normal, "plane_rms_A": rms,
            "plane_valid": bool(rank_ok and np.isfinite(rms) and rms <= plane_rms_max_A),
        })
    return out


def dna_donor_acceptor_candidates(records, cutoff_A=3.6):
    """Identify inter-nucleotide donor/acceptor distance candidates.

    This is intentionally not called a hydrogen-bond detector: protonation,
    tautomerism, explicit-H geometry and solvent mediation are not fully
    modelled. Same-residue pairs are excluded.
    """
    groups = defaultdict(dict)
    for atom in records:
        key = (atom["chain"], atom["resseq"], atom["icode"], atom["resname"])
        groups[key][atom["atom"].strip()] = np.asarray(atom["xyz"], float)
    residues = []
    for key, atoms in groups.items():
        base = _DNA_BASE_ALIASES.get(key[3].upper())
        if base:
            residues.append((key, base, atoms))
    candidates = []
    for i in range(len(residues)):
        ka, ba, aa = residues[i]
        for j in range(i+1, len(residues)):
            kb, bb, ab = residues[j]
            for donor_res, donor_base, donor_atoms, acceptor_res, acceptor_base, acceptor_atoms in (
                (ka, ba, aa, kb, bb, ab), (kb, bb, ab, ka, ba, aa)):
                for dn in _DNA_DONORS[donor_base]:
                    if dn not in donor_atoms:
                        continue
                    for an in _DNA_ACCEPTORS[acceptor_base]:
                        if an not in acceptor_atoms:
                            continue
                        d = float(np.linalg.norm(donor_atoms[dn]-acceptor_atoms[an]))
                        if 0.1 < d <= cutoff_A:
                            candidates.append({
                                "donor_residue": f"{donor_res[0]}:{donor_res[3]}{donor_res[1]}{donor_res[2]}",
                                "acceptor_residue": f"{acceptor_res[0]}:{acceptor_res[3]}{acceptor_res[1]}{acceptor_res[2]}",
                                "donor_atom": dn, "acceptor_atom": an,
                                "donor_xyz": donor_atoms[dn].copy(), "acceptor_xyz": acceptor_atoms[an].copy(),
                                "distance_A": d, "classification": "donor–acceptor distance candidate",
                                "validation": "not a validated hydrogen bond; explicit-H angular/protonation assessment required",
                            })
    return candidates


def plotly_dna_structural_view(path: str, model: int = 1, include_hydrogen: bool = False,
                               show_atoms: bool = True, show_bonds: bool = True,
                               show_base_planes: bool = True, show_backbone: bool = True,
                               show_donor_acceptor_candidates: bool = False,
                               selected_residue: str | None = None,
                               donor_acceptor_cutoff_A: float = 3.6):
    """DNA-aware molecular view with base planes and qualified contact overlays."""
    import plotly.graph_objects as go
    records = extract_atoms(path, model=model, include_hydrogen=include_hydrogen)
    if len(records) > 30000:
        raise ValueError(f"DNA molecular view limited to 30,000 atoms (found {len(records)}).")
    fig = go.Figure()
    if show_atoms:
        groups = defaultdict(list)
        for i, atom in enumerate(records):
            groups[atom["element"]].append((i, atom))
        for element, items in sorted(groups.items()):
            xyz = np.vstack([a["xyz"] for _, a in items])
            selected = [selected_residue is not None and a["residue_label"] == selected_residue for _, a in items]
            fig.add_trace(go.Scatter3d(
                x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name=f"Atoms · {element}",
                marker={"size": [6 if s else 3.5 for s in selected],
                        "color": ["#F59E0B" if s else ELEMENT_COLORS.get(element, "#9CA3AF") for s in selected],
                        "opacity": 0.95},
                text=[f'{a["residue_label"]}<br>{a["atom"]} · {element}' for _, a in items],
                customdata=[[a["residue_label"], a["atom"], int(a["residue_index"]), a["chain"], str(a["resseq"]), a["resname"]] for _, a in items],
                hovertemplate="%{text}<extra></extra>"))
    bonds = chemically_aware_bonds(path, records, model=model) if show_bonds else []
    if bonds:
        bx, by, bz = [], [], []
        for i, j, _d, _source in bonds:
            for idx in (i, j):
                bx.append(records[idx]["xyz"][0]); by.append(records[idx]["xyz"][1]); bz.append(records[idx]["xyz"][2])
            bx.append(None); by.append(None); bz.append(None)
        fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode="lines", name="Covalent connectivity",
                                   line={"color": "#9AA4B2", "width": 2}, hoverinfo="skip"))
    geometry = dna_residue_geometry(records)
    if show_base_planes:
        for item in geometry:
            if not item["plane_valid"]:
                continue
            if selected_residue and item["label"] != selected_residue:
                continue
            xyz = item["ring_xyz"]
            # A triangulated fan is a visual plane patch, not a molecular surface.
            x, y, z = xyz[:, 0].tolist(), xyz[:, 1].tolist(), xyz[:, 2].tolist()
            ii, jj, kk = [], [], []
            for k in range(1, len(xyz)-1):
                ii.append(0); jj.append(k); kk.append(k+1)
            fig.add_trace(go.Mesh3d(x=x, y=y, z=z, i=ii, j=jj, k=kk,
                                    color="#5B9BD5", opacity=0.18, name=f"Base plane · {item['label']}",
                                    hovertext=f"{item['label']} · fitted ring plane RMS {item['plane_rms_A']:.3f} Å",
                                    hoverinfo="text", showscale=False))
            c, n = item["center"], item["normal"]
            tip = c + n * 2.0
            fig.add_trace(go.Scatter3d(x=[c[0], tip[0]], y=[c[1], tip[1]], z=[c[2], tip[2]],
                                       mode="lines", name=f"Base normal · {item['label']}",
                                       line={"color": "#2563EB", "width": 4}, hoverinfo="skip"))
    if show_backbone:
        for atom_name, color in (("P", "#E59B32"), ("C1'", "#526B8A")):
            by_chain = defaultdict(list)
            for atom in records:
                if atom["atom"].strip() == atom_name:
                    by_chain[atom["chain"]].append(atom)
            for chain, items in by_chain.items():
                items.sort(key=lambda a: (a["residue_index"], a["resseq"], a["icode"]))
                if len(items) > 1:
                    xyz = np.vstack([a["xyz"] for a in items])
                    fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines",
                                               name=f"{atom_name} trace · chain {chain or 'blank'}",
                                               line={"color": color, "width": 5}, hoverinfo="skip"))
    contacts = dna_donor_acceptor_candidates(records, cutoff_A=donor_acceptor_cutoff_A) if show_donor_acceptor_candidates else []
    if contacts:
        hx, hy, hz = [], [], []
        for c in contacts:
            for found in (c["donor_xyz"], c["acceptor_xyz"]):
                hx.append(found[0]); hy.append(found[1]); hz.append(found[2])
            hx.append(None); hy.append(None); hz.append(None)
        fig.add_trace(go.Scatter3d(x=hx, y=hy, z=hz, mode="lines", name="Donor–acceptor distance candidates",
                                   line={"color": "#D9468F", "width": 5, "dash": "dash"}, hoverinfo="skip"))
    fig.update_layout(template="plotly_white", height=720, margin={"l": 0, "r": 0, "t": 45, "b": 0},
                      title="NASTr DNA-specific molecular representation",
                      scene={"xaxis_title": "X (Å)", "yaxis_title": "Y (Å)", "zaxis_title": "Z (Å)",
                             "aspectmode": "data", "bgcolor": "white"}, legend={"orientation": "h", "y": 1.02})
    meta = {"atom_count": len(records), "bond_count": len(bonds), "nucleotide_plane_count": len(geometry),
            "valid_base_plane_count": sum(x["plane_valid"] for x in geometry),
            "donor_acceptor_candidate_count": len(contacts),
            "contact_qualification": "Distance-based donor/acceptor candidates only; not validated hydrogen bonds."}
    return fig, meta, geometry, contacts


def parse_plotly_molecular_selection(event):
    """Extract the first clicked atom's stable residue/atom identity from Streamlit Plotly selection data.

    Returns None when no point with the NASTr customdata schema is selected.
    The helper accepts Streamlit's mapping-like event payload without importing Streamlit.
    """
    if event is None:
        return None
    try:
        selection = event.get("selection", {}) if hasattr(event, "get") else event.selection
        points = selection.get("points", []) if hasattr(selection, "get") else selection.points
        if not points:
            return None
        point = points[0]
        data = point.get("customdata") if hasattr(point, "get") else point.customdata
        if data is None or len(data) < 6:
            return None
        return {"residue_label": str(data[0]), "atom_name": str(data[1]),
                "residue_index": int(data[2]), "chain": str(data[3]),
                "resseq": str(data[4]), "resname": str(data[5])}
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None


def molecular_selection_report(records, residue_label, geometry=None, contacts=None):
    """Build atom-level and DNA annotation records for one selected nucleotide residue."""
    atoms = [a for a in records if a.get("residue_label") == residue_label]
    if not atoms:
        return {"atoms": [], "base_geometry": None, "contacts": []}
    geom = next((g for g in (geometry or []) if g["label"] == residue_label), None)
    linked = [c for c in (contacts or []) if c["donor_residue"] == residue_label or c["acceptor_residue"] == residue_label]
    atom_rows = [{"Atom": a["atom"].strip(), "Element": a["element"],
                  "X (Å)": float(a["xyz"][0]), "Y (Å)": float(a["xyz"][1]), "Z (Å)": float(a["xyz"][2]),
                  "Residue index": int(a["residue_index"])} for a in atoms]
    return {"atoms": atom_rows, "base_geometry": geom, "contacts": linked}
