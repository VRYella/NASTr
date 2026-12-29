"""NASTr ChimeraX Studio — Modern Streamlit User Interface."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import (
    APP_NAME, APP_SUBTITLE, AUTHOR, CHIMERAX_PRESETS, COLORS,
    DEFAULT_CURVES_FIT, DEFAULT_DNA_ONLY, DEFAULT_MIN_BP, DEFAULT_MODEL,
    DEFAULT_TEMP_K, KINK_ANGLE_CUTOFF_DEG, NAVIGATION, VERSION,
)
from compatibility import (
    detect_external_tools, parse_curves_plus_lis, parse_nuparm_prm,
    parse_pycurves_json, parse_x3dna_bp_step_pars, parse_x3dna_out,
)
from engine import (
    export_reoriented_structure, fetch_pdb, run_studio_bundle, save_upload,
)
from parameter_registry import registry_frame
from visualization import (
    backbone_bibii_figure, cdi_heatmap_figure, epistemic_uncertainty_figure,
    groove_dual_figure, kink_bend_figure, multi_engine_profile,
    parameter_atlas_sunburst, strain_decomposition_figure, tetranucleotide_rise_figure,
)
from nustruct_core.chimerax_viewer import (
    build_chimerax_3dmol_html, build_molstar_viewer_html,
    build_molviewspec_json, build_scene_primitives,
)
from nustruct_core.molecular_graphics import plotly_dna_structural_view
from nustruct_core.templates import template_inventory

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
PARAM_CIRCLE_PNG = EXAMPLES_DIR / "nastr_parameter_circle.png"
PARAM_CIRCLE_SVG = EXAMPLES_DIR / "nastr_parameter_circle.svg"


def _inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }}
        .studio-hero {{
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 58%, #0D9488 100%);
            color: #FFFFFF; padding: 1.35rem 1.75rem; border-radius: 16px;
            margin-bottom: 1.05rem; box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
        }}
        .studio-hero h1 {{ margin: 0; font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em; color: #FFFFFF; }}
        .studio-hero p {{ margin: 0.35rem 0 0 0; font-size: 0.96rem; opacity: 0.92; color: #E2E8F0; }}
        .studio-pill {{
            display: inline-block; margin-top: 0.65rem; margin-right: 0.4rem;
            padding: 0.18rem 0.65rem; border-radius: 999px;
            background: rgba(255,255,255,0.16); font-size: 0.76rem; font-weight: 600; color: #FFFFFF;
        }}
        .metric-card {{
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
            padding: 0.85rem 1rem; box-shadow: 0 2px 6px rgba(15,23,42,0.04);
        }}
        .metric-label {{ font-size: 0.73rem; font-weight: 600; color: {COLORS['muted']}; text-transform: uppercase; letter-spacing: 0.02em; }}
        .metric-val {{ font-size: 1.28rem; font-weight: 700; color: {COLORS['text']}; margin-top: 0.16rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _card(label: str, value: str) -> None:
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-val">{value}</div></div>', unsafe_allow_html=True)


def _list_examples() -> dict[str, Path]:
    found: dict[str, Path] = {}
    if EXAMPLES_DIR.exists():
        for pat in ("*.pdb", "*.cif", "*.mmcif"):
            for p in sorted(EXAMPLES_DIR.glob(pat)):
                found[p.name] = p
        bdir = EXAMPLES_DIR / "benchmarks"
        if bdir.exists():
            for pat in ("*.pdb", "*.cif", "*.mmcif"):
                for p in sorted(bdir.glob(pat)):
                    found[f"benchmarks/{p.name}"] = p
    return found


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_bundle(file_path: str, mtime: float, model: int, min_bp: int, dna_only: bool, curves_fit: bool, temperature_K: float, kink_cutoff_deg: float, helix_index: int) -> dict:
    return run_studio_bundle(file_path, model=model, min_bp=min_bp, dna_only=dna_only, curves_fit=curves_fit, temperature_K=temperature_K, kink_cutoff_deg=kink_cutoff_deg, helix_index=helix_index)


def _sidebar_controls() -> tuple[str, dict]:
    with st.sidebar:
        st.markdown(f"### 🧬 {APP_NAME} Studio")
        st.caption(f"v{VERSION} · {AUTHOR}")
        page = st.radio("Workspace", NAVIGATION, index=0)
        st.divider()
        st.markdown("#### Structure Input")
        src_mode = st.radio("Source", ["Built-in Example", "Upload PDB/mmCIF", "RCSB PDB ID"], index=0)
        active_path = st.session_state.get("active_path")
        active_label = st.session_state.get("active_label", "")
        if src_mode == "Built-in Example":
            examples = _list_examples()
            if examples:
                names = list(examples.keys())
                default_idx = names.index("1bna.pdb") if "1bna.pdb" in names else 0
                choice = st.selectbox("Example structure", names, index=default_idx)
                active_path = str(examples[choice]); active_label = choice
        elif src_mode == "Upload PDB/mmCIF":
            up = st.file_uploader("Coordinate file", type=["pdb", "ent", "cif", "mmcif", "gz"])
            if up is not None:
                active_path = save_upload(up); active_label = up.name
        else:
            pdb_id = st.text_input("4-char PDB ID", value="1BNA", max_chars=4)
            fmt = st.selectbox("Format", ["cif", "pdb"], index=0)
            if st.button("Fetch from RCSB", use_container_width=True):
                try:
                    p, _ = fetch_pdb(pdb_id, fmt=fmt)
                    st.session_state["active_path"] = p
                    st.session_state["active_label"] = f"{pdb_id.upper()}.{fmt}"
                    active_path = p; active_label = st.session_state["active_label"]
                    st.success(f"Loaded {active_label}")
                except Exception as exc:
                    st.error(str(exc))
        if active_path:
            st.session_state["active_path"] = active_path
            st.session_state["active_label"] = active_label
        st.divider()
        st.markdown("#### Engine Parameters")
        params = {
            "model": int(st.number_input("Model #", min_value=1, value=DEFAULT_MODEL, step=1)),
            "min_bp": int(st.number_input("Min bp / helix", min_value=2, value=DEFAULT_MIN_BP, step=1)),
            "dna_only": st.checkbox("DNA only", value=DEFAULT_DNA_ONLY),
            "curves_fit": st.checkbox("Curves+ ring fit", value=DEFAULT_CURVES_FIT),
            "temperature_K": float(st.number_input("Temperature (K)", min_value=200.0, max_value=450.0, value=DEFAULT_TEMP_K, step=1.0)),
            "kink_cutoff_deg": float(st.slider("Kink angle cutoff (°)", 10.0, 60.0, KINK_ANGLE_CUTOFF_DEG, 1.0)),
            "helix_index": int(st.number_input("Helix index (0-based)", min_value=0, value=0, step=1)),
        }
        return page, params


def _hero_banner() -> None:
    st.markdown(
        f"""
        <div class="studio-hero">
          <h1>🧬 {APP_NAME} ChimeraX Studio</h1>
          <p>{APP_SUBTITLE}</p>
          <span class="studio-pill">3DNA · Curves+ · NUPARM</span>
          <span class="studio-pill">3Dmol.js 2.5.5 + Mol* / .mvsj</span>
          <span class="studio-pill">Epistemic Uncertainty &amp; ΔU Strain</span>
          <span class="studio-pill">Non-B · Kinks · G4/I4 · CDI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _load_active_bundle(params: dict) -> tuple[str | None, str, dict | None]:
    path = st.session_state.get("active_path")
    label = st.session_state.get("active_label", "")
    if not path or not Path(path).exists():
        st.info("Select an example structure, upload a PDB/mmCIF file, or fetch an ID from RCSB in the sidebar.")
        return None, "", None
    mtime = Path(path).stat().st_mtime
    with st.spinner(f"Analyzing {label}…"):
        bundle = _cached_bundle(path, mtime, params["model"], params["min_bp"], params["dna_only"], params["curves_fit"], params["temperature_K"], params["kink_cutoff_deg"], params["helix_index"])
    return path, label, bundle


def _render_home(bundle: dict | None, label: str) -> None:
    c1, c2, c3, c4 = st.columns(4)
    if bundle:
        core = bundle["core"]; tel = bundle["telemetry"]
        with c1: _card("Structure", label)
        with c2: _card("Helices / Pairs", f"{len(core.get('helices', []))} / {core.get('n_pairs', 0)}")
        with c3: _card("Form / Quartets", f"{bundle['form_info'].get('form', 'n/a')} · {bundle['nonb']['n_quartets']} Q")
        with c4: _card("Runtime / Peak RAM", f"{tel['total_ms']:.0f} ms · {tel['peak_ram_mb']:.1f} MB")
    else:
        inv = template_inventory()
        with c1: _card("Parameter Domains", "8 Sectors · 40 Groups")
        with c2: _card("Templates Loaded", f"{len(inv['templates_loaded'])} Olson (2001)")
        with c3: _card("Modified Aliases", f"{inv['n_modified_aliases']} Entries")
        with c4: _card("3D Render Stack", "3Dmol.js + Mol* .mvsj")

    st.markdown("")
    left, right = st.columns([1.22, 1.0], gap="large")
    with left:
        with st.container(border=True):
            view_mode = st.radio("Parameter Atlas View", ["Circular Atlas (300 DPI)", "Interactive Sunburst"], horizontal=True, key="home_atlas_mode")
            if view_mode == "Circular Atlas (300 DPI)" and PARAM_CIRCLE_PNG.exists():
                st.image(str(PARAM_CIRCLE_PNG), use_container_width=True)
                d1, d2 = st.columns(2)
                d1.download_button("Download Atlas PNG (300 DPI)", data=PARAM_CIRCLE_PNG.read_bytes(), file_name="NASTr_parameter_circle.png", mime="image/png", use_container_width=True)
                if PARAM_CIRCLE_SVG.exists():
                    d2.download_button("Download Atlas SVG (Vector)", data=PARAM_CIRCLE_SVG.read_bytes(), file_name="NASTr_parameter_circle.svg", mime="image/svg+xml", use_container_width=True)
            else:
                st.plotly_chart(parameter_atlas_sunburst(), use_container_width=True)

    with right:
        with st.container(border=True):
            st.markdown("#### ChimeraX-Standard 3D & Scene Export")
            st.write("Four studio lighting presets, depth fog, crisp silhouettes, oriented 3D Tsukuba base-pair slabs, continuous Curves+ helical axis tubes colored by elastic strain (ΔU), quartet discs, kink rings, 2× PNG snapshots, lazy-loaded Mol* 5.12.0, and portable `.mvsj` MolViewSpec export.")
        with st.container(border=True):
            st.markdown("#### Epistemic & Mechanical Physics")
            st.write("B-factor inverse-variance weighted Kabsch frame fits, `fit_rmsd` & `origin_std_est`, Lie-algebra SO(3) step auditing with Tikhonov-regularized screw conditioning, mode-split ΔU (kBT), non-harmonic guards, tetranucleotide (`X[YZ]W`) rise / σ / k_rise, and `cgNA+` 42×42 block assembly hooks.")
        with st.container(border=True):
            st.markdown("#### Multi-Tool Audit & Original-Tool Parsers")
            st.write("Quantifies the Convention Disagreement Index (CDI) across `3DNA`, `Curves+`, and `NUPARM`, separating frame-origin shifts from axis definitions. Includes parsers for X3DNA `bp_step.pars`, NUPARM `.PRM`, Curves+ `.lis`, and `pyCurves` JSON outputs.")
        with st.container(border=True):
            st.markdown("#### Origin Reorientation & Non-B Topology")
            st.write("Exports unmodified coordinates or right-handed origin-aligned PDBs (`global_helix` internal-pair SVD +Z with central-pair +X azimuth, or `central_bp`), transforming DNA, protein, ions, and waters together. Includes analytical Gauss writhe (`Wr`, `Tw`, `Lk`), G/I-quartets, and `C:C+` i-motif screening.")


def _render_analyse_3d(path: str, label: str, bundle: dict, params: dict) -> None:
    core = bundle["core"]; hr = bundle["helix"]; tel = bundle["telemetry"]; meta = bundle["struct_meta"]
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1: _card("Helix Form", str(bundle["form_info"].get("form", "n/a")))
    with m2: _card("Base Pairs", str(core.get("n_pairs", 0)))
    with m3: _card("Modified Bases", str(bundle["n_modified_residues"]))
    with m4: _card("Kinks / Quartets", f"{len(bundle['kinks'].get('kink_steps', []))} / {bundle['nonb']['n_quartets']}")
    with m5: _card("Latency / RAM", f"{tel['total_ms']:.0f} ms / {tel['peak_ram_mb']:.1f} MB")
    st.caption(f"Atoms: {meta['n_na_atoms']} NA · {meta['n_protein_atoms']} protein · {meta['n_ion_atoms']} ions · {meta['n_water_atoms']} water · {meta['n_models']} model(s) | Templates: {', '.join(bundle['templates']['templates_loaded'])} | Curves+ lib: {Path(core.get('curves_library', '').split('(')[-1].rstrip(')')).name or core.get('curves_library', 'default')}")

    tab_3d, tab_bp, tab_grooves, tab_bb, tab_ep = st.tabs(["ChimeraX 3D Viewer", "Base Pairs & Steps", "Grooves (W & D)", "Backbone & BI/BII", "Epistemic Quality"])
    with tab_3d:
        c_ctrl = st.columns([1.4, 1.3, 1.1, 0.8, 0.8, 0.8, 0.8])
        preset_name = c_ctrl[0].selectbox("Preset", list(CHIMERAX_PRESETS.keys()), index=0)
        color_mode = c_ctrl[1].selectbox("Color overlay", ["Base Identity", "Elastic Strain (kBT)", "Epistemic Uncertainty"])
        viewer_engine = c_ctrl[2].selectbox("Renderer", ["3Dmol.js (ChimeraX)", "Mol* 5.12.0", "Offline Plotly 3D"])
        show_slabs = c_ctrl[3].checkbox("Slabs", value=True)
        show_axis = c_ctrl[4].checkbox("Axis", value=True)
        show_surface = c_ctrl[5].checkbox("Surface", value=False)
        show_kinks = c_ctrl[6].checkbox("Kinks", value=True)
        fmt = "cif" if Path(path).suffix.lower() in {".cif", ".mmcif"} else "pdb"
        coord_text = Path(path).read_text(encoding="utf-8", errors="replace")
        prims = build_scene_primitives(ref_frames_df=bundle["ref_frames_df"], axis_points=bundle["axis_points"], strain_df=bundle["strain_df"], epistemic_df=bundle["epistemic_df"], quartet_df=bundle["nonb"]["quartets"], kink_steps=bundle["kinks"].get("kink_steps", []), color_mode=color_mode, engine="3DNA")
        if viewer_engine == "3Dmol.js (ChimeraX)":
            components.html(build_chimerax_3dmol_html(coord_text, fmt=fmt, preset_name=preset_name, primitives=prims, height_px=580, show_slabs=show_slabs, show_axis=show_axis, show_surface=show_surface, show_kinks=show_kinks, color_mode=color_mode), height=595, scrolling=False)
        elif viewer_engine == "Mol* 5.12.0":
            components.html(build_molstar_viewer_html(coord_text, fmt=fmt, height_px=580), height=595, scrolling=False)
        else:
            fig3d, _, _, _ = plotly_dna_structural_view(path, model=params["model"])
            st.plotly_chart(fig3d, use_container_width=True)
        st.download_button("Download MolViewSpec (.mvsj)", data=build_molviewspec_json(Path(label).stem[:4], primitives=prims, title=f"NASTr — {label}", color_mode=color_mode), file_name=f"{Path(label).stem}.mvsj", mime="application/json")
    with tab_bp:
        if hr is None:
            st.warning("No canonical duplex helix detected — check the Mechanics & Non-B tab for G/I-quartet or i-motif motifs.")
        else:
            p_choice = st.selectbox("Compare step parameter across engines", ["Rise", "Twist", "Roll", "Tilt", "Slide", "Shift"])
            st.plotly_chart(multi_engine_profile(hr.steps, p_choice), use_container_width=True)
            if not bundle["step_audit"].empty:
                st.markdown("##### Lie-Algebra SO(3) Step & Singularity Audit")
                st.dataframe(bundle["step_audit"].round(3), use_container_width=True, hide_index=True)
            st.markdown("##### Merged Dinucleotide Steps"); st.dataframe(hr.steps.round(3), use_container_width=True, hide_index=True)
            st.markdown("##### Intra-Base-Pair Parameters"); st.dataframe(hr.bp.round(3), use_container_width=True, hide_index=True)
    with tab_grooves:
        if hr is None or hr.grooves.empty: st.info("No duplex groove profiles available for this structure.")
        else:
            st.plotly_chart(groove_dual_figure(hr.grooves), use_container_width=True)
            st.dataframe(hr.grooves.round(3), use_container_width=True, hide_index=True)
    with tab_bb:
        bb = bundle["backbone_enriched"]
        if bb.empty: st.info("No backbone torsion table available.")
        else:
            st.plotly_chart(backbone_bibii_figure(bb), use_container_width=True)
            st.dataframe(bb.round(2), use_container_width=True, hide_index=True)
    with tab_ep:
        ep = bundle["epistemic_df"]
        if ep.empty: st.info("No nucleotide ring frames fitted.")
        else:
            st.plotly_chart(epistemic_uncertainty_figure(ep), use_container_width=True)
            st.dataframe(ep.round(4), use_container_width=True, hide_index=True)


def _render_mechanics_nonb(bundle: dict, params: dict) -> None:
    st.markdown("### Elastic Frustration, Tetranucleotides, Kinks & Non-B Motifs")
    tab_el, tab_tetra, tab_kink, tab_nb = st.tabs(["Elastic Strain (ΔU)", "Tetranucleotides (4-mer)", "Kinks & Writhe", "G4/I4 Quartets & i-Motif"])
    with tab_el:
        sdf = bundle["strain_df"]; smeta = bundle["strain_meta"]
        if sdf.empty: st.info("At least 4 valid duplex steps are required for elastic strain scoring.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            with c1: _card("Mean ΔU", f"{smeta['mean_delta_U_kBT']:.2f} kBT")
            with c2: _card("Max ΔU", f"{smeta['max_delta_U_kBT']:.2f} kBT")
            with c3: _card("Non-Harmonic Steps", str(smeta["n_non_harmonic"]))
            with c4: _card("Reference", "Empirical Shrunk" if "empirical" in smeta["ref_source"] else "User Matrix")
            st.plotly_chart(strain_decomposition_figure(sdf), use_container_width=True)
            st.dataframe(sdf.round(3), use_container_width=True, hide_index=True)
            st.caption(f"Reference source: `{smeta['ref_source']}` at {smeta['temperature_K']:.1f} K (kBT = {smeta['kBT_kcal_mol']:.4f} kcal/mol).")
    with tab_tetra:
        tdf = bundle["tetra_df"]
        if tdf.empty: st.info("Requires internal 4-mer context (at least 4 consecutive canonical steps).")
        else:
            st.plotly_chart(tetranucleotide_rise_figure(tdf), use_container_width=True)
            st.dataframe(tdf.round(3), use_container_width=True, hide_index=True)
    with tab_kink:
        sa = bundle["step_audit"]; wr = bundle["writhe"]
        c1, c2, c3, c4 = st.columns(4)
        with c1: _card("Kink Steps", str(bundle["kinks"].get("kink_steps", [])) or "None")
        with c2: _card("Twist (Tw)", f"{wr['Tw']:.3f} turns")
        with c3: _card("Writhe (Wr)", f"{wr['Wr']:.4f} turns")
        with c4: _card("Linking (Lk)", f"{wr['Lk']:.3f} turns")
        if not sa.empty: st.plotly_chart(kink_bend_figure(sa, kink_cutoff_deg=params["kink_cutoff_deg"]), use_container_width=True)
    with tab_nb:
        nb = bundle["nonb"]
        st.markdown(f"**Detected G/I-Quadruplex Quartets:** `{nb['n_quartets']}` · **C:C+ i-Motif Candidates:** `{nb['n_imotif_cc_plus']}`")
        if not nb["quartets"].empty: st.dataframe(nb["quartets"], use_container_width=True, hide_index=True)
        if not nb["imotif_pairs"].empty: st.dataframe(nb["imotif_pairs"], use_container_width=True, hide_index=True)
        if nb["quartets"].empty and nb["imotif_pairs"].empty: st.info("No G/I-quartets or short N3···N3 C:C+ i-motif pairs detected in this model.")


def _render_benchmark_cdi(bundle: dict) -> None:
    st.markdown("### Convention Disagreement Index (CDI) & External Tool Comparison")
    cdi = bundle["cdi_df"]
    if not cdi.empty:
        st.plotly_chart(cdi_heatmap_figure(cdi), use_container_width=True)
        st.dataframe(cdi.round(4), use_container_width=True, hide_index=True)
    else:
        st.info("Load a duplex structure with multiple engines available to view CDI decomposition.")
    st.divider()
    st.markdown("#### Installed External Reference Binaries (PATH Check)")
    st.json(detect_external_tools())
    st.markdown("#### Upload External Tool Outputs for Direct Cross-Check")
    tool_type = st.selectbox("Output format", ["X3DNA .out", "X3DNA bp_step.pars", "NUPARM .PRM", "Curves+ .lis", "pyCurves .json"])
    ext_up = st.file_uploader("Upload external tool output file", key="ext_bench_file")
    if ext_up is not None:
        txt = ext_up.getvalue().decode("utf-8", errors="replace")
        try:
            if tool_type == "X3DNA .out":
                parsed = parse_x3dna_out(txt)
                for k, df in parsed.items():
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        st.markdown(f"**X3DNA `{k}`**"); st.dataframe(df, use_container_width=True, hide_index=True)
            elif tool_type == "X3DNA bp_step.pars":
                st.dataframe(parse_x3dna_bp_step_pars(txt), use_container_width=True, hide_index=True)
            elif tool_type == "NUPARM .PRM":
                parsed = parse_nuparm_prm(txt)
                for k, df in parsed.items():
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        st.markdown(f"**NUPARM `{k}`**"); st.dataframe(df, use_container_width=True, hide_index=True)
            elif tool_type == "Curves+ .lis":
                parsed = parse_curves_plus_lis(txt)
                for k, val in parsed.items():
                    if isinstance(val, pd.DataFrame) and not val.empty:
                        st.markdown(f"**Curves+ `{k}`**"); st.dataframe(val, use_container_width=True, hide_index=True)
                    elif isinstance(val, list):
                        for si, df in enumerate(val, 1):
                            if isinstance(df, pd.DataFrame) and not df.empty:
                                st.markdown(f"**Curves+ backbone strand {si}**"); st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                res = parse_pycurves_json(txt); st.write("Top-level JSON keys:", res["top_keys"])
        except Exception as exc:
            st.error(f"Could not parse file: {exc}")


def _render_reorient_export(path: str, label: str, bundle: dict) -> None:
    st.markdown("### Crystal Origin Reorientation & Reproducible Exports")
    rf = bundle["ref_frames_df"]
    mode = st.radio("Alignment mode (DNA, protein, ions & waters transform together)", ["global_helix", "central_bp", "none"], index=0, horizontal=True)
    bp_idx = None
    if mode == "central_bp" and not rf.empty:
        max_lvl = max(1, len(rf[rf["engine"] == "3DNA"]))
        bp_idx = int(st.number_input("Base-pair index (0-based)", min_value=0, max_value=max_lvl - 1, value=max_lvl // 2))
    if st.button("Compute Reoriented Structure", type="primary"):
        try:
            pdb_out, tf = export_reoriented_structure(path, rf, mode=mode, engine="3DNA", bp_index=bp_idx)
            c1, c2, c3 = st.columns(3)
            with c1: _card("Explained Axis Ratio", f"{tf.explained_axis_ratio:.4f}")
            with c2: _card("det(R)", f"{tf.det_R:.6f}")
            with c3: _card("Ortho Error", f"{tf.ortho_err:.2e}")
            if tf.mode == "global_helix" and tf.explained_axis_ratio < 0.90:
                st.warning("Axis linearity < 0.90 (strongly bent/curved DNA such as a nucleosome). Consider `central_bp` for local inspection.")
            st.download_button(f"Download Reoriented PDB ({mode})", data=pdb_out, file_name=f"{Path(label).stem}_{mode}.pdb", mime="chemical/x-pdb")
        except Exception as exc:
            st.error(str(exc))
    st.divider()
    hr = bundle["helix"]
    if hr is not None:
        st.download_button("Download Merged Steps (CSV)", hr.steps.to_csv(index=False), f"{Path(label).stem}_steps.csv", "text/csv")
        st.download_button("Download Grooves W/D (CSV)", hr.grooves.to_csv(index=False), f"{Path(label).stem}_grooves.csv", "text/csv")
    if not bundle["strain_df"].empty:
        st.download_button("Download Elastic Strain ΔU (CSV)", bundle["strain_df"].to_csv(index=False), f"{Path(label).stem}_strain.csv", "text/csv")
    if not bundle["cdi_df"].empty:
        st.download_button("Download CDI Report (CSV)", bundle["cdi_df"].to_csv(index=False), f"{Path(label).stem}_cdi.csv", "text/csv")


def _render_docs() -> None:
    st.markdown("### Parameter Registry & Scientific Conventions")
    inv = template_inventory()
    st.write(f"Core frame fitting uses Olson et al. (2001) standard Tsukuba base templates bundled in `nustruct_core/data/templates/` (**{len(inv['templates_loaded'])}** templates: `{', '.join(inv['templates_loaded'])}`), **{inv['n_modified_aliases']}** modified-base aliases (merging X3DNA `baselist.dat`, NUPARM `*Variants.name`, and curated epigenetic/damaged overrides), and Curves+ `standard_b.lib`. Reorientation exports preserve rigid-body distances across DNA, protein, ions, and waters. Crystallographic B-factors provide a lower-bound coordinate-precision proxy (static disorder and thermal motion are conflated).")
    st.dataframe(registry_frame(), use_container_width=True, hide_index=True)


def render_app() -> None:
    _inject_css()
    page, params = _sidebar_controls()
    _hero_banner()
    if page == "Documentation": _render_docs(); return
    if page == "Studio Home":
        _render_home(None, st.session_state.get("active_label", ""))
        return
    path, label, bundle = _load_active_bundle(params)
    if bundle is None or path is None: return
    if page == "Analyse & ChimeraX 3D": _render_analyse_3d(path, label, bundle, params)
    elif page == "Mechanics & Non-B": _render_mechanics_nonb(bundle, params)
    elif page == "Benchmark & CDI": _render_benchmark_cdi(bundle)
    elif page == "Reorient & Export": _render_reorient_export(path, label, bundle)
