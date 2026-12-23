"""Streamlit page renderers. Scientific calculations are delegated to engine.py."""
from __future__ import annotations
import os, tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
from config import APP_NAME, APP_SUBTITLE, COLORS, NAVIGATION, PARAMETER_CATEGORIES
from engine import fetch_pdb, save_upload, run_analysis, engine_tables, compare_structures, export_result, compare_structures_sequence_aware, build_interaction_graph_for_helix, export_compatibility_result, build_whole_structure_interactions, benchmark_interactions_dssr, run_dssr_reference
from parameter_registry import available_parameters, registry_frame
from visualization import parameter_profile, multi_engine_profile, structure_trace, delta_profile, groove_geometry_profile, curvature_profile, flexibility_profile, stiffness_heatmap, stiffness_matrix_heatmap, sequence_wedge_profile, predicted_intrinsic_path, advanced_structure_3d, reference_frame_explorer, frame_transform_report
from advanced_dna_analysis import advanced_dna_report
from nustruct_core.molecular_graphics import plotly_atomistic_view, plotly_dna_structural_view, frame_svg_string, rdkit_molecule_svg, extract_atoms, parse_plotly_molecular_selection, molecular_selection_report
from nustruct_core.frames import Frame3D
from nustruct_core.correspondence import build_helix_correspondence, selected_correspondence, engine_rows_for_levels

def inject_style():
    st.markdown(f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
    html,body,[class*='css']{{font-family:Inter,'Plus Jakarta Sans',Arial,sans-serif;background:#F3F6FA;}}
    .block-container{{max-width:1600px;padding-top:1.15rem;padding-bottom:2.5rem;}}
    .nastr-hero{{background:radial-gradient(circle at 85% 15%,rgba(34,211,238,.23),transparent 28%),linear-gradient(118deg,#081426 0%,#102C43 55%,#075766 100%);padding:1.55rem 1.8rem;border:1px solid rgba(148,210,226,.24);border-radius:20px;color:white;box-shadow:0 12px 34px rgba(8,20,38,.18);position:relative;overflow:hidden;}}
    .nastr-hero h1{{color:white;margin:0;font-size:2.35rem;font-weight:800;letter-spacing:-.045em;}}
    .nastr-hero p{{color:#D9F4F8;margin:.35rem 0 0;opacity:.96;font-size:1rem;}}
    .nastr-card{{background:rgba(255,255,255,.94);border:1px solid #DCE5EE;border-left:4px solid #0E7490;border-radius:14px;padding:1rem 1.1rem;margin:.4rem 0;box-shadow:0 5px 18px rgba(15,35,55,.055);}}
    .nastr-muted{{color:#64748B;font-size:.9rem;}}
    div[data-testid='stMetric']{{background:linear-gradient(180deg,#FFFFFF 0%,#F8FBFD 100%);border:1px solid #DCE5EE;padding:.75rem .9rem;border-radius:13px;box-shadow:0 3px 12px rgba(15,35,55,.04);}}
    div[data-testid='stMetric'] label{{color:#526579;font-weight:600;}}
    button[data-baseweb='tab']{{font-weight:700;}}
    .stTabs [data-baseweb='tab-list']{{gap:.35rem;}}
    .stTabs [data-baseweb='tab']{{border-radius:9px 9px 0 0;padding:.55rem .9rem;}}
    div[data-testid='stPlotlyChart']{{background:#FFFFFF;border:1px solid #E2EAF1;border-radius:14px;padding:.25rem;box-shadow:0 4px 16px rgba(15,35,55,.035);}}
    </style>""",unsafe_allow_html=True)

def hero(): st.markdown(f'<div class="nastr-hero"><h1>{APP_NAME}</h1><p>{APP_SUBTITLE}</p></div>',unsafe_allow_html=True)
def section(title,desc=None):
    st.markdown(f"<h3 style='border-left:5px solid {COLORS['primary']};padding-left:.65rem;margin-top:.7rem'>{title}</h3>",unsafe_allow_html=True)
    if desc: st.caption(desc)
def init_state():
    for k,v in {"structure_a":None,"structure_b":None,"result_a":None,"result_b":None,"source_a_name":"","source_b_name":"","advanced_dna_report":None}.items(): st.session_state.setdefault(k,v)

def render_home():
    hero(); left,right=st.columns([1,1],gap="large")
    with left:
        img=Path(__file__).parent/"examples"/"nbdcircle.JPG"
        if img.exists(): st.image(str(img),use_container_width=True)
        else: st.markdown("<div class='nastr-card'><h2>DNA · RNA · Higher-order structures</h2></div>",unsafe_allow_html=True)
    with right: st.markdown("<div class='nastr-card'><h3>Scientific foundation</h3><p>NASTr combines established nucleic-acid geometry analyses with an extensible architecture for interaction networks, structural heterogeneity, protein recognition and noncanonical architectures.</p><ul><li>Four workspaces: Home, Upload & Analyse, Results & Download, Documentation</li><li>Selectable 3DNA, Curves+ and NUPARM geometry engines</li><li>Whole-structure multi-partner nucleotide interaction detection</li><li>Donor–acceptor contacts, edge labels, stacking, triples and G-quartet candidates</li></ul></div>",unsafe_allow_html=True)
    section("Analysis workspaces","Each engine has a separate results view. Parameter availability is resolved from actual calculation output.")
    cols=st.columns(4)
    for col,(name,desc,color) in zip(cols,[("3DNA","Base-pair and base-step geometry",COLORS['primary']),("Curves+","Helical axis, grooves and backbone",COLORS['curves']),("NUPARM","Sequence-dependent geometry",COLORS['nuparm']),("Advanced","Interactions and structural dynamics",COLORS['secondary'])]):
        with col: st.markdown(f"<div class='nastr-card' style='border-left-color:{color};min-height:115px'><b>{name}</b><p class='nastr-muted'>{desc}</p></div>",unsafe_allow_html=True)
    st.info("Alpha status: the current DNAgeom Python core is integrated. This is not yet a validated replacement for native 3DNA, Curves+ or NUPARM.")

def render_input():
    section("Structure input","Upload coordinate files or retrieve an experimental structure from RCSB PDB.")
    exmap={"Canonical B-DNA · 1BNA":"1bna.pdb","B-DNA · 355D":"355d.pdb","A-DNA fibre":"fiber_A-DNA_18bp.pdb","Z-DNA fibre":"fiber_Z-DNA_20bp.pdb","DNA triplex":"fiber_TAT_triplex.pdb","Poly(I) quadruplex":"fiber_polyI_quadruplex.pdb","DNA–protein complex · 1TC3":"1tc3_complex.pdb"}
    ec1,ec2=st.columns([3,1])
    with ec1: example=st.selectbox("Or load a bundled example structure",["Choose an example"]+list(exmap),key="example_choice")
    with ec2:
        st.write("")
        if st.button("Load example",disabled=example=="Choose an example"):
            ep=Path(__file__).parent/"examples"/exmap[example]
            st.session_state.structure_a=str(ep); st.session_state.source_a_name=ep.name; st.session_state.structure_b=None; st.session_state.result_a=None; st.session_state.result_b=None; st.session_state.interaction_graph=None; st.session_state.advanced_dna_report=None
            st.success(f"Loaded example: {ep.name}")
    mode=st.radio("Structure source",["Upload coordinate file","Retrieve from RCSB PDB","Compare two structures"],horizontal=True,key="input_mode")
    with st.expander("Analysis settings",expanded=False):
        c1,c2,c3=st.columns(3); model=c1.number_input("Model number",1,value=1,step=1); min_bp=c2.number_input("Minimum base pairs per helix",2,100,4); dna_only=c3.checkbox("DNA only",False)
        curves_fit=st.checkbox("Fit Curves+ axis",True); multiplex=st.checkbox("Detect higher-order multiplexes",True)
        native_check=st.checkbox("Run installed native 3DNA / Curves+ / NUPARM programs for validation (local installations only)",False)
        st.session_state.analysis_model=int(model)
    if mode=="Upload coordinate file":
        f=st.file_uploader("Upload PDB / mmCIF",type=["pdb","ent","cif","mmcif","gz"],key="upload_a")
        if f and st.button("Load structure",type="primary"):
            try: st.session_state.structure_a=save_upload(f); st.session_state.source_a_name=f.name; st.session_state.structure_b=None; st.session_state.result_a=None; st.session_state.advanced_dna_report=None; st.success(f"Loaded {f.name}")
            except Exception as e: st.error(str(e))
    elif mode=="Retrieve from RCSB PDB":
        pid=st.text_input("RCSB PDB identifier",placeholder="e.g. 1BNA",max_chars=4).upper(); fmt=st.selectbox("Coordinate format",["mmCIF","PDB"])
        if st.button("Retrieve structure",type="primary"):
            try:
                p,url=fetch_pdb(pid,fmt); st.session_state.structure_a=p; st.session_state.source_a_name=f"{pid}.{fmt.lower()}"; st.session_state.result_a=None; st.session_state.advanced_dna_report=None; st.success(f"Retrieved {pid} from RCSB PDB."); st.caption(url)
            except Exception as e: st.error(f"PDB retrieval failed: {e}")
    else:
        ca,cb=st.columns(2)
        with ca: st.markdown("**Structure A**"); fa=st.file_uploader("Upload A",type=["pdb","ent","cif","mmcif","gz"],key="compare_a"); pa=st.text_input("Or PDB ID A",key="pdb_a",max_chars=4)
        with cb: st.markdown("**Structure B**"); fb=st.file_uploader("Upload B",type=["pdb","ent","cif","mmcif","gz"],key="compare_b"); pb=st.text_input("Or PDB ID B",key="pdb_b",max_chars=4)
        if st.button("Load both structures",type="primary"):
            try:
                if fa: st.session_state.structure_a=save_upload(fa); st.session_state.source_a_name=fa.name
                elif pa.strip(): st.session_state.structure_a,_=fetch_pdb(pa)
                else: raise ValueError("Provide Structure A as an upload or PDB ID.")
                if fb: st.session_state.structure_b=save_upload(fb); st.session_state.source_b_name=fb.name
                elif pb.strip(): st.session_state.structure_b,_=fetch_pdb(pb)
                else: raise ValueError("Provide Structure B as an upload or PDB ID.")
                st.session_state.result_a=None; st.session_state.result_b=None; st.session_state.interaction_graph=None; st.session_state.advanced_dna_report=None; st.success("Both structures loaded.")
            except Exception as e: st.error(str(e))
    if st.session_state.structure_a: st.success(f"Structure A ready: {st.session_state.source_a_name or Path(st.session_state.structure_a).name}")
    if st.session_state.structure_b: st.success(f"Structure B ready: {st.session_state.source_b_name or Path(st.session_state.structure_b).name}")
    section("Choose analyses", "Select the structural engines and whole-structure interaction modules to run.")
    engine_choices = st.multiselect("Structural geometry engines", ["3DNA", "Curves+", "NUPARM"], default=["3DNA", "Curves+", "NUPARM"], key="selected_engines")
    analysis_scope = st.radio("Analysis scope", ["Full structural analysis", "Interaction analysis only", "Geometry engines only"], horizontal=True, key="analysis_scope")
    interaction_mode = st.radio("Whole-structure interaction detection", ["Run all interaction analyses", "Base interactions only", "Base interactions + stacking", "Higher-order motifs (triples and G-quartets)"], horizontal=True, key="interaction_mode")
    c1,c2,c3=st.columns(3)
    with c1: run_edges=st.checkbox("Classify Watson–Crick / Hoogsteen / sugar edges",True)
    with c2: run_hbond=st.checkbox("Evaluate donor–acceptor contacts and explicit-H angles",True)
    with c3: run_motifs=st.checkbox("Detect base triples and G-quartets",True)
    with st.expander("Interaction geometry thresholds", expanded=False):
        da_cut=st.slider("Donor–acceptor maximum distance (Å)",2.8,4.2,3.6,0.1)
        angle_cut=st.slider("Minimum D–H···A angle (degrees)",90,180,120,5)
        neighbour_cut=st.slider("Base-centroid neighbourhood radius (Å)",8.0,18.0,13.0,0.5)
        plane_cut=st.slider("Maximum G-quartet centroid plane RMS (Å)",0.3,2.0,1.0,0.1)
    if st.session_state.structure_a and st.button("Run selected NASTr analyses",type="primary",key="run_main"):
        try:
            with st.spinner("Analysing nucleotide geometry and whole-structure interaction networks..."):
                if analysis_scope != "Interaction analysis only":
                    st.session_state.result_a=run_analysis(st.session_state.structure_a,int(model),int(min_bp),dna_only,curves_fit,multiplex,native_check)
                    if st.session_state.structure_b: st.session_state.result_b=run_analysis(st.session_state.structure_b,int(model),int(min_bp),dna_only,curves_fit,multiplex,native_check)
                if analysis_scope != "Geometry engines only":
                    opts=dict(base_neighbour_cutoff=float(neighbour_cut), donor_acceptor_cutoff=float(da_cut), min_dha_angle=float(angle_cut), include_stacking=(interaction_mode in ("Run all interaction analyses", "Base interactions + stacking")), include_donor_acceptor=bool(run_hbond), include_higher_order=bool(run_motifs), classify_edges=bool(run_edges))
                    st.session_state.whole_interaction_graph=build_whole_structure_interactions(st.session_state.structure_a,int(model),**opts)
                    st.session_state.interaction_graph=st.session_state.whole_interaction_graph
            st.success("Selected analyses completed. Open Results & Download to inspect outputs.")
        except Exception as e: st.error(f"Analysis failed: {e}"); st.exception(e)
    r=st.session_state.result_a
    if r:
        section("Structure summary"); a,b,c,d=st.columns(4); a.metric("Nucleotides",r.get("n_nucleotides",0)); b.metric("Detected base pairs",r.get("n_pairs",0)); c.metric("Duplex helices",len(r.get("helices",[]))); d.metric("Higher-order assemblies",len(r.get("multiplexes",[])))
        if not r.get("helices"): st.warning("No duplex meeting the minimum base-pair threshold was detected.")
        for i,h in enumerate(r.get("helices",[]),1): st.write(f"**Helix {i}:** {h.helix.describe()}")
        for i,m in enumerate(r.get("multiplexes",[]),1):
            with st.expander(f"Higher-order assembly {i}"): st.text(m.summary)
        try:
            with st.expander("Interactive 3D nucleotide trace",expanded=False):
                model_no=int(st.session_state.get("analysis_model",1))
                st.plotly_chart(structure_trace(st.session_state.structure_a,model_no),use_container_width=True)
        except Exception as e: st.caption(f"3D preview unavailable: {e}")

def render_engine(engine):
    section(f"{engine} analysis","Engine-specific results preserve the method's own parameter conventions."); r=st.session_state.result_a
    if not r: st.info("Load a structure and run analysis in Structure Input first."); return
    if not r.get("helices"): st.warning("No eligible duplex detected."); return
    hi=st.selectbox("Detected helix",range(len(r["helices"])),format_func=lambda x:f"Helix {x+1} · {r['helices'][x].helix.nbp} bp · {r['helices'][x].helix.kind}",key=f"{engine}_helix")
    hr=r["helices"][hi]; tables=engine_tables(hr,engine)
    groups=available_parameters(engine,tables)
    cats=list(groups)
    if not cats: st.warning(f"No registered {engine} parameters are available for this structure."); return
    category=st.selectbox("Parameter category",cats,key=f"{engine}_category")
    descriptors=groups[category]
    table_choices=list(dict.fromkeys(p.engine_columns[engine][0] for p in descriptors))
    table_key=st.selectbox("Parameter representation",table_choices,format_func=lambda k:{"bp":"Base-pair table","bl":"NUPARM base-local table","step":"Base-step table","helical":"Local helical table","axis":"Curves+ axis table","groove":"Groove table","backbone":"Backbone table","global":"NUPARM global table","global_axis":"NUPARM global-axis table"}.get(k,k),key=f"{engine}_{category}_representation") if len(table_choices)>1 else table_choices[0]
    df=tables[table_key]
    descriptors=[p for p in descriptors if p.engine_columns[engine][0]==table_key and p.engine_columns[engine][1] in df.columns]
    labels={p.label:p.engine_columns[engine][1] for p in descriptors}
    st.caption(PARAMETER_CATEGORIES[category]["description"])
    st.caption("Registry records retain native column names, units and comparability notes.")
    st.caption("Intra-base internal ring geometry is registered as a planned category but is not currently calculated by these engines.")
    selected=st.multiselect("Select parameters to visualize",list(labels),default=list(labels)[:min(3,len(labels))],key=f"{engine}_{table_key}_params")
    for label in selected:
        col=labels[label]; fig=parameter_profile(df,col,f"{label} · {engine}")
        if fig: st.plotly_chart(fig,use_container_width=True)
    with st.expander("Numerical results",expanded=True): st.dataframe(df,use_container_width=True,hide_index=True)
    st.download_button(f"Download {engine} {table_key} CSV",df.to_csv(index=False).encode(),file_name=f"nastr_{engine.replace('+','plus')}_{table_key}.csv",mime="text/csv")
    st.caption("Only parameters returned by the engine are selectable. Intra-base parameters are not inferred from base-pair or base-step tables.")

def render_advanced():
    section("Advanced DNA geometry, mechanics and dynamics", "Groove architecture, observed curvature, ensemble flexibility and effective stiffness are reported with explicit data requirements and scientific limitations.")
    r=st.session_state.result_a
    if not r:
        st.info("Load and analyse a DNA structure first.")
        return
    path=st.session_state.get("structure_a")
    c1,c2=st.columns([1,2])
    with c1: temp=st.number_input("Ensemble temperature (K)",min_value=1.0,max_value=1000.0,value=300.0,step=1.0)
    with c2: st.caption("Temperature is used only for the harmonic covariance-based effective stiffness estimate. It does not turn a static structure into a dynamic model.")
    if st.button("Run comprehensive advanced DNA analysis",type="primary",key="run_advanced_dna"):
        try:
            with st.spinner("Calculating groove geometry, curvature and ensemble descriptors..."):
                st.session_state.advanced_dna_report=advanced_dna_report(path,r,temperature_K=temp,include_ensemble=True)
            st.success("Advanced DNA analysis completed. Review the coverage and method qualifications below.")
        except Exception as e:
            st.error(f"Advanced DNA analysis failed: {e}")
    report=st.session_state.get("advanced_dna_report")
    if not report:
        st.info("Run the advanced analysis to generate these results.")
        return
    cov=report["coverage"]
    st.markdown("### Interactive 3D structural explorer")
    flex_for_view=report.get("ensemble",{}).get("rmsf")
    view=advanced_structure_3d(path,model=int(st.session_state.get("analysis_model",1)),flexibility=flex_for_view)
    if view is not None: st.plotly_chart(view,use_container_width=True,config={"displaylogo":False,"scrollZoom":True})
    st.markdown("### Central molecular inspection workspace")
    st.caption("Select an atom directly in the 3D molecular view. The selected nucleotide is resolved to its atomic coordinates, fitted base-plane diagnostics and any qualified donor–acceptor distance candidates. Use the structural parameter explorer below to inspect engine-derived base-pair and step values; engine-specific definitions remain separate.")
    st.markdown("### Atomistic molecular graphics")
    st.caption("Element-coded atomic coordinates with explicit PDB/mmCIF connectivity where available and conservative standard-residue templates. Unknown ligand connectivity is not guessed; inspect bond provenance before chemical interpretation.")
    g1,g2,g3=st.columns(3)
    with g1: show_h=st.checkbox("Include hydrogen atoms",value=False,key="mol_include_h")
    with g2: show_b=st.checkbox("Show candidate bonds",value=True,key="mol_show_bonds")
    with g3: show_bb=st.checkbox("Show backbone traces",value=True,key="mol_show_backbone")
    show_rings=st.checkbox("Emphasize nucleobase ring connectivity",value=True,key="mol_show_base_rings")
    atom_records=extract_atoms(path,model=int(st.session_state.get("analysis_model",1)),include_hydrogen=show_h)
    residue_options=sorted({a["residue_label"] for a in atom_records if a.get("base") or a["resname"].upper() in {"A","C","G","T","U","DA","DC","DG","DT","DU"}})
    selected_residue=st.selectbox("Highlight nucleotide",["None"]+residue_options,key="mol_selected_residue")
    backend=st.radio("Molecular rendering backend",["Plotly · interactive browser view","PyVista / VTK · high-quality 3D render"],horizontal=True,key="mol_backend")
    if backend.startswith("Plotly"):
        st.info("The interactive Plotly molecular view below is the primary inspection surface; atom selection and DNA-specific annotations are integrated there.")
    else:
        try:
            try:
                from nustruct_core.molecular_graphics import pyvista_scene
                plotter,atommeta=pyvista_scene(path,model=int(st.session_state.get("analysis_model",1)),include_hydrogen=show_h,show_bonds=show_b)
                try: rendered=plotter.screenshot(return_img=True)
                finally: plotter.close()
            except ImportError:
                from nustruct_core.molecular_graphics import vtk_scene_image
                rendered,atommeta=vtk_scene_image(path,model=int(st.session_state.get("analysis_model",1)),include_hydrogen=show_h,show_bonds=show_b)
            st.image(rendered,caption=f"PyVista / VTK render · {atommeta['atom_count']:,} atoms",use_container_width=True)
            st.caption(atommeta["bond_warning"])
        except Exception as e:
            st.warning(f"PyVista rendering is unavailable in this environment: {e}. Select the Plotly backend or install the optional visualization dependencies.")
    with st.expander("DNA-specific molecular representation", expanded=True):
        st.caption("Base planes are least-squares fits to canonical base-ring atoms. Dashed magenta connectors, when enabled, indicate short donor–acceptor distance candidates only; they are not validated hydrogen bonds.")
        d1, d2, d3 = st.columns(3)
        with d1: dna_planes = st.checkbox("Show fitted base planes and normals", value=True, key="dna_show_planes")
        with d2: dna_contacts = st.checkbox("Show donor–acceptor candidates", value=False, key="dna_show_da_candidates")
        with d3: dna_atoms = st.checkbox("Show atom markers", value=True, key="dna_show_atoms")
        da_cutoff = st.slider("Donor–acceptor distance cutoff (Å)", 2.8, 4.2, 3.6, 0.1, key="dna_da_cutoff")
        try:
            dnafig, dnameta, plane_data, contact_data = plotly_dna_structural_view(
                path, model=int(st.session_state.get("analysis_model", 1)), include_hydrogen=show_h,
                show_atoms=dna_atoms, show_bonds=show_b, show_base_planes=dna_planes,
                show_backbone=show_bb, show_donor_acceptor_candidates=dna_contacts,
                selected_residue=None if selected_residue == "None" else selected_residue,
                donor_acceptor_cutoff_A=float(da_cutoff))
            try:
                selection_event = st.plotly_chart(
                    dnafig, use_container_width=True,
                    config={"displaylogo": False, "scrollZoom": True},
                    key="nastr_central_molecular_view", on_select="rerun", selection_mode="points")
            except TypeError:
                selection_event = None
                st.plotly_chart(dnafig, use_container_width=True,
                                config={"displaylogo": False, "scrollZoom": True})
                st.caption("Atom-click selection requires a Streamlit version supporting Plotly selection events; residue selection remains available below.")
            clicked = parse_plotly_molecular_selection(selection_event)
            active_residue = clicked["residue_label"] if clicked else (None if selected_residue == "None" else selected_residue)
            if active_residue:
                selected_report = molecular_selection_report(atom_records, active_residue, plane_data, contact_data)
                st.markdown("#### Selected molecular site · " + active_residue)
                if clicked:
                    st.caption(f"Clicked atom: {clicked['atom_name']} · residue index {clicked['residue_index']}")
                atom_table = pd.DataFrame(selected_report["atoms"])
                st.dataframe(atom_table, use_container_width=True, hide_index=True)
                geom = selected_report["base_geometry"]
                if geom:
                    q1, q2, q3 = st.columns(3)
                    q1.metric("Base", geom["base"])
                    q2.metric("Plane fit RMS", f"{geom['plane_rms_A']:.3f} Å")
                    q3.metric("Plane fit", "Valid" if geom["plane_valid"] else "Invalid")
                    st.caption("Base-plane normal (display convention only): " + ", ".join(f"{v:.4f}" for v in geom["normal"]))
                if selected_report["contacts"]:
                    st.dataframe(pd.DataFrame([{k:v for k,v in c.items() if not k.endswith("_xyz")} for c in selected_report["contacts"]]), use_container_width=True, hide_index=True)
                else:
                    st.caption("No donor–acceptor distance candidates involving this residue were reported at the selected cutoff.")
                # Resolve the clicked molecular residue through the detected helix
                # correspondence, then expose engine-native rows for that site.
                st.markdown("#### Residue-to-base-pair correspondence")
                matched = []
                for hi, hr in enumerate(r.get("helices", []), 1):
                    cmap = build_helix_correspondence(hr.helix, hr.results)
                    site = selected_correspondence(cmap, active_residue)
                    if not site.empty:
                        matched.append((hi, hr, site))
                if not matched:
                    st.info("This nucleotide is not assigned to a detected duplex base pair. It remains available for atom-level and whole-structure interaction inspection; no base-pair or step parameters are assigned by inference.")
                else:
                    for hi, hr, site in matched:
                        st.caption(f"Detected helix {hi} · base-pair level {int(site.helix_level.iloc[0])} · {site.pair_name.iloc[0]}")
                        st.dataframe(site[["helix_level","strand","residue_label","base","pair_name","is_watson_crick","antiparallel"]], use_container_width=True, hide_index=True)
                        level = int(site.helix_level.iloc[0])
                        engine_data = engine_rows_for_levels(hr, [level])
                        if engine_data:
                            for (engine_name, parameter_kind), parameter_df in engine_data.items():
                                st.markdown(f"**{engine_name} · {parameter_kind.replace('_',' ')}**")
                                st.dataframe(parameter_df, use_container_width=True, hide_index=True)
                        else:
                            st.caption("No engine parameter rows are available at this base-pair level.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Nucleotide base planes", dnameta["valid_base_plane_count"])
            m2.metric("Resolved covalent bonds", dnameta["bond_count"])
            m3.metric("Donor–acceptor candidates", dnameta["donor_acceptor_candidate_count"])
            if plane_data:
                ptab = pd.DataFrame([{"Residue": x["label"], "Base": x["base"], "Plane RMS (Å)": x["plane_rms_A"], "Valid": x["plane_valid"], "Normal X": x["normal"][0], "Normal Y": x["normal"][1], "Normal Z": x["normal"][2]} for x in plane_data])
                with st.expander("Base-plane geometry and fit diagnostics", expanded=False):
                    st.dataframe(ptab, use_container_width=True, hide_index=True)
                    st.download_button("Download base-plane geometry CSV", ptab.to_csv(index=False).encode(), "NASTr_base_plane_geometry.csv", "text/csv")
            if contact_data:
                ctab = pd.DataFrame([{k: v for k, v in x.items() if not k.endswith("_xyz")} for x in contact_data])
                with st.expander("Donor–acceptor distance candidates", expanded=False):
                    st.dataframe(ctab, use_container_width=True, hide_index=True)
                    st.download_button("Download donor–acceptor candidates CSV", ctab.to_csv(index=False).encode(), "NASTr_donor_acceptor_candidates.csv", "text/csv")
                st.warning("These are distance-filtered donor/acceptor candidates. They are not hydrogen-bond assignments because explicit-H directionality, protonation and tautomer states are not fully validated.")
        except Exception as e:
            st.error(f"DNA-specific molecular representation unavailable: {e}")
    with st.expander("Chemical component / ligand depiction (RDKit)",expanded=False):
        smiles=st.text_input("SMILES",placeholder="Paste a ligand or chemical-component SMILES",key="nastr_ligand_smiles")
        legend=st.text_input("Component label",value="Ligand",key="nastr_ligand_label")
        if st.button("Generate 2D chemical depiction",key="nastr_rdkit_draw"):
            if not smiles.strip(): st.warning("Enter a SMILES string first.")
            else:
                try:
                    svg=rdkit_molecule_svg(smiles.strip(),legend=legend.strip())
                    st.image(svg.encode("utf-8"),caption="RDKit 2D chemical depiction")
                    st.download_button("Download ligand SVG",svg.encode("utf-8"),file_name="NASTr_ligand.svg",mime="image/svg+xml",key="nastr_ligand_svg_download")
                except Exception as e: st.error(f"RDKit depiction failed: {e}")
    st.markdown("### Reference-frame and transformation explorer")
    st.caption("The displayed triads are the exported engine-specific base-pair frames. Red, green and blue denote the native x, y and z axes. NUPARM axes are shown as constructed, without orthogonalisation.")
    detected_helices = r.get("helices", [])
    if detected_helices:
        hidx = st.selectbox("Detected duplex", range(len(detected_helices)), format_func=lambda x: f"Helix {x+1}", key="frame_helix_select")
        hr = detected_helices[hidx]
        ft = getattr(hr, "frame_tables", {}) or {}
        fr = ft.get("reference_frames", pd.DataFrame())
        if not fr.empty:
            engines = [e for e in ("3DNA", "Curves+", "NUPARM") if e in set(fr.engine)]
            eidx = st.selectbox("Reference-frame method", engines, key="frame_engine_select")
            edata = fr[fr.engine == eidx].sort_values("level")
            levels = edata.level.astype(int).tolist()
            bp_level = st.select_slider("Selected base-pair frame", options=levels, value=levels[0], key="frame_level_select")
            show_all = st.checkbox("Show all base-pair frames", value=True, key="show_all_reference_frames")
            axis_len = st.slider("Axis display length (Å)", 1.0, 8.0, 3.0, 0.5, key="frame_axis_length")
            ff = reference_frame_explorer(ft, eidx, int(bp_level), float(axis_len), show_all)
            if ff is not None:
                st.plotly_chart(ff, use_container_width=True, config={"displaylogo":False,"scrollZoom":True})
            chosen = edata[edata.level == bp_level].iloc[0]
            m1,m2,m3=st.columns(3)
            m1.metric("SO(3) frame", "Valid" if bool(chosen.valid_SO3) else "Native / non-SO(3)")
            m2.metric("Orthogonality error", f"{chosen.orthogonality_error:.3g}" if pd.notna(chosen.orthogonality_error) else "N/A")
            m3.metric("Determinant", f"{chosen.determinant:.5f}" if pd.notna(chosen.determinant) else "N/A")
            with st.expander("Selected frame matrix and origin", expanded=True):
                st.write("Origin (Å)", chosen[["origin_x_A","origin_y_A","origin_z_A"]].to_dict())
                matrix = pd.DataFrame([[chosen[f"R{i}{j}"] for j in range(1,4)] for i in range(1,4)], index=["Lab X","Lab Y","Lab Z"], columns=["Local x","Local y","Local z"])
                st.dataframe(matrix, use_container_width=True)
                if bool(chosen.valid_SO3):
                    try:
                        selected_frame=Frame3D(np.array([[chosen[f"R{i}{j}"] for j in range(1,4)] for i in range(1,4)],float),np.array([chosen.origin_x_A,chosen.origin_y_A,chosen.origin_z_A],float),f"{eidx} BP {bp_level}")
                        frame_svg=frame_svg_string(selected_frame,title=f"{eidx} · base-pair frame {bp_level}")
                        st.download_button("Download editable reference-frame SVG",frame_svg.encode("utf-8"),file_name=f"NASTr_{eidx.replace('+','plus')}_bp{bp_level}_frame.svg",mime="image/svg+xml")
                    except Exception as e: st.caption(f"SVG frame export unavailable: {e}")
            native_result = hr.results.get(eidx, {})
            bp_table = native_result.get("bp") if isinstance(native_result, dict) else None
            if isinstance(bp_table, pd.DataFrame) and not bp_table.empty:
                bp_row = bp_table.iloc[min(max(int(bp_level)-1, 0), len(bp_table)-1)]
                with st.expander("Parameters associated with selected base-pair level", expanded=True):
                    st.dataframe(bp_row.to_frame("value"), use_container_width=True)
            step_table = native_result.get("step") if isinstance(native_result, dict) else None
            if isinstance(step_table, pd.DataFrame) and not step_table.empty and int(bp_level) <= len(step_table):
                step_row = step_table.iloc[int(bp_level)-1]
                with st.expander("Following base-pair step parameters", expanded=False):
                    st.dataframe(step_row.to_frame("value"), use_container_width=True)
            transform = frame_transform_report(ft, eidx, int(bp_level))
            if transform is not None:
                with st.expander("Adjacent base-pair transformation", expanded=False):
                    st.caption("T maps coordinates in the next frame into the selected frame: x_i = R_(i←i+1) x_(i+1) + t_(i←i+1).")
                    T = pd.DataFrame([[transform[f"T{i}{j}"] for j in range(1,5)] for i in range(1,5)], index=["X","Y","Z","1"], columns=["x","y","z","1"])
                    st.dataframe(T, use_container_width=True)
                    st.json({k: float(transform[k]) for k in ["rotation_vector_x_rad","rotation_vector_y_rad","rotation_vector_z_rad","rotation_angle_rad","translation_x_A","translation_y_A","translation_z_A"]})
            st.download_button("Download reference frames CSV", fr.to_csv(index=False).encode(), "NASTr_reference_frames.csv", "text/csv")
            tr=ft.get("frame_transforms",pd.DataFrame())
            if not tr.empty: st.download_button("Download frame transformations CSV", tr.to_csv(index=False).encode(), "NASTr_frame_transforms.csv", "text/csv")
        else:
            st.info("No base-pair reference frames were exported for the detected duplex.")
    st.markdown("### Structural coverage")
    st.dataframe(cov,use_container_width=True,hide_index=True)
    grooves=report["grooves"]; curvature=report["curvature"]; ens=report["ensemble"]
    tabs=st.tabs(["Groove geometry","Intrinsic / observed curvature","Dynamic flexibility","Mechanical stiffness","Mathematical methods"])
    with tabs[0]:
        if grooves.empty: st.warning("No groove measurements were returned for this structure.")
        else:
            fig=groove_geometry_profile(grooves)
            if fig: st.plotly_chart(fig,use_container_width=True)
            st.caption("Curves+ groove widths and phosphate-reference measurements are retained as separate definitions; they are not averaged or silently treated as equivalent.")
            st.dataframe(grooves,use_container_width=True,hide_index=True)
            st.download_button("Download groove geometry CSV",grooves.to_csv(index=False).encode(),"NASTr_groove_geometry.csv","text/csv")
    with tabs[1]:
        if curvature.empty: st.warning("At least three ordered base pairs are required for the current discrete curvature estimate.")
        else:
            fig=curvature_profile(curvature)
            if fig: st.plotly_chart(fig,use_container_width=True)
            st.warning("These values describe curvature observed in the supplied coordinates. A sequence-only intrinsic-curvature prediction is not yet implemented; that requires a validated sequence-dependent wedge/roll parameter set.")
            st.dataframe(curvature,use_container_width=True,hide_index=True)
            st.download_button("Download curvature CSV",curvature.to_csv(index=False).encode(),"NASTr_curvature.csv","text/csv")
        intrinsic_list=report.get("intrinsic_curvatures",[])
        if len(intrinsic_list)>1:
            ih=st.selectbox("Duplex for sequence-dependent curvature",range(len(intrinsic_list)),format_func=lambda x:f"Helix {intrinsic_list[x].get('helix',x+1)}",key="bmht_helix_select")
            intrinsic=intrinsic_list[ih]
        elif intrinsic_list:
            intrinsic=intrinsic_list[0]
        else:
            intrinsic=report.get("intrinsic_curvature",{})
        st.markdown("### Sequence-dependent intrinsic curvature")
        if intrinsic.get("status")=="available":
            summary=intrinsic.get("summary",{})
            st.caption(f"Model: {summary.get('model')} · Sequence length: {summary.get('sequence_length')} bp")
            f1=sequence_wedge_profile(intrinsic.get("steps"))
            if f1: st.plotly_chart(f1,use_container_width=True)
            f2=predicted_intrinsic_path(intrinsic.get("path"))
            if f2: st.plotly_chart(f2,use_container_width=True)
            st.dataframe(intrinsic.get("steps"),use_container_width=True,hide_index=True)
            st.download_button("Download sequence wedge parameters CSV",intrinsic["steps"].to_csv(index=False).encode(),"NASTr_sequence_wedges_BMHT.csv","text/csv")
            st.info(summary.get("limitations",""))
        else: st.warning(intrinsic.get("reason","Sequence curvature model unavailable."))
    with tabs[2]:
        if ens.get("status")!="available": st.warning(ens.get("reason","Ensemble data unavailable."))
        else:
            st.metric("Coordinate models used",len(ens["models"]))
            fig=flexibility_profile(ens["rmsf"])
            if fig: st.plotly_chart(fig,use_container_width=True)
            st.dataframe(ens["rmsf"],use_container_width=True,hide_index=True)
            st.download_button("Download dynamic flexibility CSV",ens["rmsf"].to_csv(index=False).encode(),"NASTr_dynamic_flexibility.csv","text/csv")
        st.caption("Dynamic flexibility is estimated from multi-model coordinate fluctuations after rigid-body alignment. For MD trajectories, a trajectory reader and equilibration/temporal-correlation analysis are still required.")
    with tabs[3]:
        stiff=ens.get("stiffness",pd.DataFrame())
        if stiff.empty: st.warning("Effective mechanical stiffness is unavailable. A sufficiently sampled multi-model ensemble with complete, matched step parameters is required.")
        else:
            m1,m2=st.tabs(["Deformation covariance","Effective stiffness matrix"])
            with m1:
                fig=stiffness_heatmap(ens.get("covariance"))
                if fig: st.plotly_chart(fig,use_container_width=True)
            with m2:
                kfig=stiffness_matrix_heatmap(ens.get("stiffness_matrix"))
                if kfig: st.plotly_chart(kfig,use_container_width=True)
                kmat=ens.get("stiffness_matrix")
                if isinstance(kmat,pd.DataFrame) and not kmat.empty: st.dataframe(kmat,use_container_width=True)
            st.dataframe(stiff,use_container_width=True,hide_index=True)
            st.download_button("Download effective stiffness CSV",stiff.to_csv(index=False).encode(),"NASTr_effective_stiffness.csv","text/csv")
        st.caption("The current estimate uses K = kBT C⁻¹ with a small ridge regularizer. It is an effective harmonic approximation, not a force-field-derived stiffness or a universal material constant. Pooled step observations are not independent replicates.")
    with tabs[4]:
        st.markdown(r"""**Discrete centreline curvature**

For three consecutive base-pair midpoint coordinates, let the chord vectors be **a** and **b**, with lengths a and b. The turning angle is

\[\phi=\cos^{-1}\left(rac{\mathbf a\cdot\mathbf b}{\|\mathbf a\|\|\mathbf b\|}
ight)\]

The local discrete curvature is

\[\kappa=rac{2\sin(\phi/2)}{(\|\mathbf a\|+\|\mathbf b\|)/2}\quad [\mathrm{\AA}^{-1}]\]

**Ensemble positional flexibility**

After Kabsch alignment of each model to a reference using common C1′ anchors, nucleotide RMSF is

\[\mathrm{RMSF}_i=\sqrt{rac{1}{M}\sum_{m=1}^{M}\|\mathbf r_{im}-ar{\mathbf r}_i\|^2}\]

**Effective harmonic stiffness**

For a deformation vector \(\mathbf q\) with ensemble covariance \(\mathbf C\), the harmonic approximation is

\[\mathbf Kpprox k_BT\mathbf C^{-1}\]

This estimate requires an equilibrated ensemble, adequate sampling and careful interpretation of correlated observations. It is not computed from one structure.""")
        for note in ens.get("method",{}).get("warnings",[]): st.warning(note)
        st.json(ens.get("method",{}))


def render_comparison():
    section("Comparative analysis","Compare methods on one structure or compare two structures using one engine."); r=st.session_state.result_a
    if not r: st.info("Run an analysis first."); return
    mode=st.radio("Comparison mode",["Methods on Structure A","Structure A vs Structure B"],horizontal=True)
    if mode=="Methods on Structure A":
        if not r.get("helices"): st.warning("No duplex available."); return
        hi=st.selectbox("Helix",range(len(r["helices"])),format_func=lambda x:f"Helix {x+1}",key="method_compare_helix"); hr=r["helices"][hi]
        available=[k for k in ("step","bp","helical","groove") if isinstance(getattr(hr,k,None),pd.DataFrame) and not getattr(hr,k).empty]
        if not available: st.info("No merged comparison table available."); return
        table=st.selectbox("Parameter table",available); merged=getattr(hr,table); params=list(dict.fromkeys(c.split("|")[0] for c in merged.columns if "|" in c))
        if not params: st.info("No shared parameter columns available."); return
        p=st.selectbox("Parameter",params); st.plotly_chart(multi_engine_profile(merged,p),use_container_width=True)
        stats=hr.step_stats if table=="step" else hr.bp_stats if table=="bp" else hr.helical_stats if table=="helical" else hr.groove_stats
        if stats is not None and not stats.empty: st.dataframe(stats,use_container_width=True,hide_index=True)
    else:
        rb=st.session_state.result_b
        if not rb: st.info("Load and analyse Structure B in Structure Input."); return
        eng=st.selectbox("Analysis engine",["3DNA","Curves+","NUPARM"]); maxh=min(len(r.get("helices",[])),len(rb.get("helices",[])))
        if maxh==0: st.warning("A duplex was not detected in both structures."); return
        ha=st.selectbox("Structure A helix",range(len(r.get("helices",[]))),format_func=lambda x:f"Helix {x+1}",key="seqcmp_ha")
        hb=st.selectbox("Structure B helix",range(len(rb.get("helices",[]))),format_func=lambda x:f"Helix {x+1}",key="seqcmp_hb")
        comp=compare_structures_sequence_aware(r,rb,eng,ha,hb)
        if "error" in comp: st.warning(comp["error"]); return
        st.markdown("**Sequence alignment**")
        st.code(comp["alignment_A"]+"\n"+comp["alignment_B"])
        c=st.columns(3); c[0].metric("Aligned positions",len(comp["aligned_positions"])); c[1].metric("Sequence identity",f"{comp['identity_fraction']:.1%}"); c[2].metric("Pair-origin RMSD",f"{comp['pair_origin_aligned_RMSD_A']:.3f} Å" if pd.notna(comp['pair_origin_aligned_RMSD_A']) else "NA")
        st.caption(comp["note"])
        with st.expander("Residue correspondence",expanded=False): st.dataframe(comp["aligned_positions"],use_container_width=True,hide_index=True)
        if not comp["parameter_summary"].empty:
            st.dataframe(comp["parameter_summary"],use_container_width=True,hide_index=True)
            key=st.selectbox("Position-resolved comparison table",list(comp["position_tables"]))
            df=comp["position_tables"][key]; st.dataframe(df,use_container_width=True,hide_index=True)
            st.download_button("Download position-resolved comparison CSV",df.to_csv(index=False).encode(),file_name=f"nastr_sequence_aligned_{eng}_{key}.csv",mime="text/csv")
        else: st.info("No comparable residue-indexed parameter rows were available after sequence alignment.")

def render_documentation():
    section("Documentation and scientific scope")
    st.markdown("""### Current implementation
NASTr alpha uses the uploaded DNAgeom Python core for nucleotide recognition, duplex detection and selected 3DNA-, Curves+- and NUPARM-style calculations. These are independent Python implementations, not calls to the native executables.

### Parameter categories
Intra-base geometry is not yet a complete implemented category. Base-pair, base-step, helical, groove, backbone and global categories are populated only where the current engine returns corresponding data. Matching names do not guarantee matching mathematical definitions.

### Advanced DNA geometry, curvature, mechanics and dynamics
- Groove geometry preserves Curves+-style spline widths/depths and 3DNA-style phosphate-reference widths as separate definitions.
- Observed structural curvature is calculated from base-pair midpoint coordinates. Sequence-dependent intrinsic curvature is separately predicted with the empirical BMHT dinucleotide wedge model; it is a model-based ground-state tendency, not an atomistic structure.
- Dynamic flexibility uses aligned multi-model coordinate ensembles to calculate nucleotide C1′ RMSF and base-normal angular fluctuations.
- Effective mechanical stiffness is estimated from within-step ensemble covariance using a harmonic approximation. It is unavailable for single-model structures and is not a force-field-derived material constant.
- Full equations, units, rotation conventions, assumptions and validation requirements are provided in `docs/ADVANCED_DNA_GEOMETRY_MECHANICS_DYNAMICS.md`.

### Known limitations
- Whole-structure interaction analysis now searches all recognized nucleotide residues in the selected coordinate model, including non-helical regions, using spatially indexed base-centroid neighbourhoods and atom-level donor/acceptor screening.
- Structure A/B comparison now uses global sequence alignment of the first detected helix strand and residue-mapped parameter rows; pair-origin RMSD is a rigid-body superposition of aligned base-pair origins, not all-atom RMSD.
- Donor–acceptor contacts are chemically restricted by canonical-base atom-role templates. Explicit D–H···A angles are evaluated only when hydrogens are present and assignable; missing hydrogens are not inferred. Edge assignment and cis/trans geometry remain first-pass/proxy classifications, not full Leontis–Westhof assignments.
- Advanced ensemble and DNA–protein recognition modules remain planned.
- Compatibility exports retain engine-specific table names and columns with CSV/TSV/JSON/Excel formats and a manifest. They are not byte-identical native output files; numerical equivalence still requires independent native executable benchmarks.
- NMR ensemble statistics, MD trajectory analysis and comprehensive protein-interface analysis are not implemented in this alpha.

### References
- Lu XJ, Olson WK. 3DNA. *Nucleic Acids Research* (2003). DOI: [10.1093/nar/gkg680](https://doi.org/10.1093/nar/gkg680).
- Lu XJ, Olson WK. 3DNA. *Nature Protocols* (2008). DOI: [10.1038/nprot.2008.104](https://doi.org/10.1038/nprot.2008.104).
- Lavery R et al. Curves+. *Nucleic Acids Research* (2009). DOI: [10.1093/nar/gkp608](https://doi.org/10.1093/nar/gkp608).
- Bansal M, Bhattacharyya D, Ravi B. NUPARM and NUCGEN. *CABIOS* (1995). DOI: [10.1093/bioinformatics/11.3.281](https://doi.org/10.1093/bioinformatics/11.3.281).
""")
    section("Central parameter registry","The registry records each parameter's scope, unit, engine-specific table/column mapping, implementation status and comparability class.")
    reg=registry_frame()
    st.dataframe(reg,use_container_width=True,hide_index=True)
    st.download_button("Download complete parameter registry (CSV)",reg.to_csv(index=False).encode(),file_name="NASTr_parameter_registry.csv",mime="text/csv")

def render_download():
    r=st.session_state.result_a
    if not r: st.info("Run an analysis before exporting."); return
    section("Export complete analysis")
    if st.button("Prepare legacy-compatible and NASTr exports",type="primary"):
        try:
            out=tempfile.mkdtemp(prefix="nastr_export_"); paths=export_result(r,out); paths += export_compatibility_result(r,out); import zipfile
            zpath=os.path.join(out,"NASTr_results.zip")
            with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
                for p in paths: z.write(p,arcname=os.path.relpath(p,out))
                for fn in os.listdir(out):
                    fp=os.path.join(out,fn)
                    if fp!=zpath and os.path.isfile(fp) and fp not in paths: z.write(fp,arcname=fn)
            with open(zpath,"rb") as fh: data=fh.read()
            st.download_button("Download NASTr results ZIP",data,file_name="NASTr_results.zip",mime="application/zip"); st.success(f"Prepared {len(paths)} primary export files.")
        except Exception as e: st.error(f"Export failed: {e}")

def render_results():
    section("Structural analysis results", "Inspect geometry outputs and the generalized interaction network across all recognized nucleotide residues.")
    r=st.session_state.result_a
    if r:
        a,b,c,d=st.columns(4); a.metric("Nucleotides",r.get("n_nucleotides",0)); b.metric("Detected base pairs",r.get("n_pairs",0)); c.metric("Duplex helices",len(r.get("helices",[]))); d.metric("Higher-order assemblies",len(r.get("multiplexes",[])))
        engines=st.session_state.get("selected_engines",["3DNA","Curves+","NUPARM"])
        if engines and r.get("helices"):
            engine=st.radio("Geometry engine",engines,horizontal=True,key="results_engine")
            render_engine(engine)
        elif not r.get("helices"):
            st.info("No duplex met the selected minimum base-pair threshold. Whole-structure interaction results can still be available below.")
    graph=st.session_state.get("whole_interaction_graph")
    if graph:
        section("Whole-structure interaction network", "All recognized nucleotide residues in the selected coordinate model are considered, not only residues assigned to a detected helix.")
        m=graph["summary"]; cols=st.columns(6)
        for col,key,label in zip(cols,["nucleotide_residues","donor_acceptor_contacts","residue_pair_interactions","stacking_candidates","base_triple_candidates","g_quartet_candidates"],["Nucleotide residues","D–A contacts","Residue-pair interactions","Stacking candidates","Base triples","G-quartets"]): col.metric(label,m[key])
        tabs=st.tabs(["Nucleotide nodes","Donor–acceptor contacts","Base interactions","Stacking","Base triples","G-quartets","Method & limitations"])
        keys=["nodes","donor_acceptor_contacts","base_interactions","stacking_candidates","base_triples","g_quartets"]
        for tab,key in zip(tabs,keys):
            with tab:
                df=graph[key]; st.dataframe(df,use_container_width=True,hide_index=True)
                if not df.empty: st.download_button(f"Download {key}.csv",df.to_csv(index=False).encode(),file_name=f"NASTr_{key}.csv",mime="text/csv",key=f"dl_{key}")
        with tabs[6]:
            for k,v in graph["method"].items(): st.markdown(f"**{k.replace('_',' ').title()}:** {v}")
        st.markdown("**DSSR benchmark:** upload a DSSR JSON export to compare residue-pair calls. Exact residue identifier mapping must be checked for the DSSR version used.")
        dssr=st.file_uploader("DSSR JSON or normalized reference CSV",type=["json","csv"],key="dssr_json")
        if st.button("Run locally installed DSSR on this structure",key="run_local_dssr"):
            if not st.session_state.get("structure_a"):
                st.warning("No coordinate file is available.")
            else:
                try:
                    dpath=os.path.join(tempfile.gettempdir(),"NASTr_DSSR_reference.json")
                    run_info=run_dssr_reference(st.session_state.structure_a,dpath)
                    st.session_state.dssr_generated_path=dpath
                    st.success("DSSR JSON reference generated locally.")
                except Exception as e: st.warning(str(e))
        if dssr and st.button("Compare NASTr calls with DSSR",key="run_dssr_benchmark"):
            import tempfile
            fd,path=tempfile.mkstemp(suffix=Path(dssr.name).suffix.lower()); os.close(fd)
            with open(path,"wb") as fh: fh.write(dssr.getbuffer())
            try:
                metrics=benchmark_interactions_dssr(graph,path); st.session_state.dssr_metrics=metrics
            except Exception as e: st.error(f"DSSR comparison failed: {e}")
        if st.session_state.get("dssr_generated_path") and os.path.exists(st.session_state.dssr_generated_path):
            with open(st.session_state.dssr_generated_path,"rb") as fh: st.download_button("Download DSSR reference JSON",fh.read(),file_name="NASTr_DSSR_reference.json",mime="application/json")
            if st.button("Benchmark against generated DSSR JSON",key="benchmark_generated_dssr"):
                try: st.session_state.dssr_metrics=benchmark_interactions_dssr(graph,st.session_state.dssr_generated_path)
                except Exception as e: st.error(f"DSSR comparison failed: {e}")
        if st.session_state.get("dssr_metrics"):
            st.json(st.session_state.dssr_metrics)
    elif not r:
        st.info("No results are available yet. Load a structure and run analyses in Upload & Analyse.")
    if r:
        section("Download complete analysis")
        if st.button("Prepare complete NASTr results archive",type="primary"):
            try:
                out=tempfile.mkdtemp(prefix="nastr_export_"); paths=export_result(r,out); paths += export_compatibility_result(r,out)
                import zipfile
                graph=st.session_state.get("whole_interaction_graph")
                if graph:
                    for key,df in graph.items():
                        if isinstance(df,pd.DataFrame):
                            fp=os.path.join(out,f"interaction_{key}.csv"); df.to_csv(fp,index=False); paths.append(fp)
                    mf=os.path.join(out,"interaction_method.json")
                    import json
                    with open(mf,"w",encoding="utf-8") as fh: json.dump(graph["method"],fh,indent=2)
                    paths.append(mf)
                adv=st.session_state.get("advanced_dna_report")
                if adv:
                    advanced_tables={"grooves":adv.get("grooves"),"observed_curvature":adv.get("curvature"),"coverage":adv.get("coverage")}
                    intr=adv.get("intrinsic_curvature",{}); intr_list=adv.get("intrinsic_curvatures",[]); ens=adv.get("ensemble",{})
                    def combine_intrinsic(table):
                        frames=[item[table] for item in intr_list if isinstance(item.get(table),pd.DataFrame) and not item[table].empty]
                        return pd.concat(frames,ignore_index=True) if frames else intr.get(table)
                    advanced_tables.update({"sequence_wedges":combine_intrinsic("steps"),"sequence_axis_path":combine_intrinsic("path"),"sequence_curvature":combine_intrinsic("curvature"),
                        "ensemble_rmsf":ens.get("rmsf"),"effective_stiffness":ens.get("stiffness"),"effective_stiffness_matrix":ens.get("stiffness_matrix"),"deformation_covariance":ens.get("covariance")})
                    for key,df in advanced_tables.items():
                        if isinstance(df,pd.DataFrame):
                            fp=os.path.join(out,f"advanced_{key}.csv"); df.to_csv(fp,index=True if key=="deformation_covariance" else False); paths.append(fp)
                    with open(os.path.join(out,"advanced_analysis_methods.json"),"w",encoding="utf-8") as fh:
                        json.dump({"intrinsic_curvature":intr.get("summary",{}),"ensemble":ens.get("method",{}),"ensemble_status":ens.get("status"),"ensemble_reason":ens.get("reason")},fh,indent=2,default=str)
                    paths.append(os.path.join(out,"advanced_analysis_methods.json"))
                zpath=os.path.join(out,"NASTr_results.zip")
                with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
                    for p in paths: z.write(p,arcname=os.path.relpath(p,out))
                with open(zpath,"rb") as fh: data=fh.read()
                st.download_button("Download NASTr results ZIP",data,file_name="NASTr_results.zip",mime="application/zip")
            except Exception as e: st.error(f"Export failed: {e}")
    if r:
        with st.expander("Advanced DNA geometry · groove architecture · intrinsic curvature · mechanics · dynamics",expanded=True):
            render_advanced()


def render_app():
    init_state(); inject_style(); tabs=st.tabs(NAVIGATION)
    renderers=[render_home,render_input,render_results,render_documentation]
    for tab,renderer in zip(tabs,renderers):
        with tab: renderer()
