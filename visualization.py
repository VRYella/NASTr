"""Plotly visualization helpers for NASTr."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from config import COLORS, ENGINE_COLORS, PLOT_TEMPLATE, PLOT_HEIGHT

def parameter_profile(df: pd.DataFrame, parameter: str, title: str, x_candidates=("step", "bp", "level")):
    if parameter not in df.columns: return None
    x = next((c for c in x_candidates if c in df.columns), df.columns[0])
    fig = px.line(df, x=x, y=parameter, markers=True, title=title, template=PLOT_TEMPLATE)
    fig.update_layout(height=PLOT_HEIGHT, margin=dict(l=25,r=20,t=55,b=45), font=dict(family="Inter, Arial", size=12), showlegend=False)
    fig.update_traces(line=dict(width=2.4, color=COLORS["primary"]), marker=dict(size=6))
    fig.update_xaxes(showgrid=False, title=x); fig.update_yaxes(gridcolor="#E7EAF0", zerolinecolor="#CBD5E1")
    return fig

def multi_engine_profile(merged: pd.DataFrame, parameter: str):
    fig = go.Figure(); x = "step" if "step" in merged else "bp"
    for engine in ("3DNA", "NUPARM", "Curves+"):
        col = f"{parameter}|{engine}"
        if col in merged: fig.add_trace(go.Scatter(x=merged[x], y=merged[col], mode="lines+markers", name=engine, line=dict(width=2, color=ENGINE_COLORS[engine])))
    fig.update_layout(template=PLOT_TEMPLATE, height=PLOT_HEIGHT, title=f"{parameter}: method comparison", margin=dict(l=25,r=20,t=55,b=45), font=dict(family="Inter, Arial", size=12))
    fig.update_xaxes(title=x, showgrid=False); fig.update_yaxes(gridcolor="#E7EAF0")
    return fig


def structure_trace(path: str, model: int = 1):
    """Interactive C1-prime trace of recognized nucleotides, grouped by chain."""
    from nustruct_core.structure import read_structure, nucleotides
    residues = nucleotides(read_structure(path, model=model))
    fig = go.Figure()
    chains = sorted({r.chain for r in residues})
    palette = px.colors.qualitative.Safe
    for i, chain in enumerate(chains):
        rr = [r for r in residues if r.chain == chain and "C1'" in r.atoms]
        if not rr: continue
        xyz = [r.atoms["C1'"] for r in rr]
        fig.add_trace(go.Scatter3d(x=[v[0] for v in xyz], y=[v[1] for v in xyz], z=[v[2] for v in xyz],
            mode="lines+markers", name=f"Chain {chain or '(blank)'}",
            text=[f"{r.label} ({r.resname})" for r in rr], hovertemplate="%{text}<extra></extra>",
            line=dict(width=5, color=palette[i % len(palette)]), marker=dict(size=3)))
    fig.update_layout(template=PLOT_TEMPLATE, height=520, title="Nucleotide backbone trace (C1′ positions)",
        margin=dict(l=0,r=0,t=50,b=0), scene=dict(xaxis_title="X (Å)",yaxis_title="Y (Å)",zaxis_title="Z (Å)",
        aspectmode="data", bgcolor="white"), legend=dict(orientation="h",y=1.02))
    return fig


def delta_profile(df: pd.DataFrame, parameter: str, title: str = "Parameter difference"):
    """Plot a position-resolved parameter-difference table when available."""
    if df is None or df.empty or parameter not in df.columns:
        return None
    x = next((c for c in ("position", "step", "bp", "level", "position_A") if c in df.columns), df.columns[0])
    fig = px.bar(df, x=x, y=parameter, title=title, template=PLOT_TEMPLATE)
    fig.update_layout(height=PLOT_HEIGHT, margin=dict(l=25, r=20, t=55, b=45),
                      font=dict(family="Inter, Arial", size=12), showlegend=False)
    fig.update_xaxes(showgrid=False, title=x)
    fig.update_yaxes(gridcolor="#E7EAF0", zeroline=True, zerolinecolor="#94A3B8")
    return fig


def groove_geometry_profile(df: pd.DataFrame):
    """Interactive, source-labelled major/minor groove profile."""
    if df is None or df.empty: return None
    fig=go.Figure()
    candidates=[("Curves+ minor W","Minor groove width · Curves+","#2563EB"),
                ("Curves+ major W","Major groove width · Curves+","#D97706"),
                ("minor_PP-5.8","Minor groove P–P reference","#0F766E"),
                ("major_PP-5.8","Major groove P–P reference","#9333EA")]
    x="level" if "level" in df else df.columns[0]
    for col,label,color in candidates:
        if col in df and pd.to_numeric(df[col],errors="coerce").notna().any():
            fig.add_trace(go.Scatter(x=df[x],y=df[col],mode="lines+markers",name=label,
                line=dict(width=2.8,color=color),marker=dict(size=5),connectgaps=False))
    fig.update_layout(template="plotly_white",height=460,margin=dict(l=55,r=25,t=55,b=55),
        title="DNA groove geometry along the duplex",font=dict(family="Inter, Arial",size=13),
        hovermode="x unified",legend=dict(orientation="h",y=1.12))
    fig.update_xaxes(title="Base-pair level",showgrid=False); fig.update_yaxes(title="Width (Å)",gridcolor="#E8EDF3")
    return fig


def curvature_profile(df: pd.DataFrame):
    if df is None or df.empty: return None
    fig=go.Figure()
    if "curvature_A_inv" in df:
        fig.add_trace(go.Scatter(x=df.base_pair_position,y=df.curvature_A_inv,mode="lines+markers",name="Observed curvature",
            line=dict(width=3,color="#0F766E"),marker=dict(size=6),connectgaps=False,
            customdata=np.c_[df.turning_angle_deg,df.radius_of_curvature_A],
            hovertemplate="Position %{x}<br>Curvature %{y:.4f} Å⁻¹<br>Turn %{customdata[0]:.2f}°<br>Radius %{customdata[1]:.2f} Å<extra></extra>"))
    if "step_bend_magnitude_deg" in df:
        fig.add_trace(go.Scatter(x=df.base_pair_position,y=df.step_bend_magnitude_deg,mode="lines",name="Step bend magnitude (°)",
            yaxis="y2",line=dict(width=2,dash="dot",color="#D97706")))
    fig.update_layout(template="plotly_white",height=460,margin=dict(l=60,r=60,t=55,b=55),title="Local DNA curvature and step bending",
        font=dict(family="Inter, Arial",size=13),hovermode="x unified",yaxis=dict(title="Curvature (Å⁻¹)",gridcolor="#E8EDF3"),
        yaxis2=dict(title="Step bend (°)",overlaying="y",side="right",showgrid=False),legend=dict(orientation="h",y=1.12))
    fig.update_xaxes(title="Base-pair position",showgrid=False)
    return fig


def flexibility_profile(rmsf: pd.DataFrame):
    if rmsf is None or rmsf.empty: return None
    fig=go.Figure()
    labels=[f"{r.chain}:{r.base}{r.resseq}{r.icode}" for r in rmsf.itertuples()]
    fig.add_trace(go.Scatter(x=list(range(1,len(rmsf)+1)),y=rmsf.RMSF_A,mode="lines+markers",name="C1′ RMSF",
        line=dict(width=2.8,color="#7C3AED"),marker=dict(size=6),text=labels,
        customdata=rmsf.base_normal_angular_RMS_deg,
        hovertemplate="%{text}<br>RMSF %{y:.3f} Å<br>Base-normal RMS fluctuation %{customdata:.2f}°<extra></extra>"))
    fig.update_layout(template="plotly_white",height=450,margin=dict(l=55,r=25,t=55,b=55),title="Ensemble-derived DNA positional flexibility",
        font=dict(family="Inter, Arial",size=13),hovermode="x unified")
    fig.update_xaxes(title="Common nucleotide index",showgrid=False); fig.update_yaxes(title="RMSF (Å)",gridcolor="#E8EDF3")
    return fig


def stiffness_heatmap(covariance: pd.DataFrame):
    if covariance is None or covariance.empty: return None
    fig=go.Figure(go.Heatmap(z=covariance.to_numpy(float),x=list(covariance.columns),y=list(covariance.index),
        colorscale="RdBu",zmid=0,colorbar=dict(title="Covariance"),hovertemplate="%{y} × %{x}<br>%{z:.4g}<extra></extra>"))
    fig.update_layout(template="plotly_white",height=470,margin=dict(l=70,r=30,t=55,b=60),title="DNA step-deformation covariance matrix",
        font=dict(family="Inter, Arial",size=13),xaxis_title="Deformation coordinate",yaxis_title="Deformation coordinate")
    return fig


def sequence_wedge_profile(steps: pd.DataFrame):
    if steps is None or steps.empty: return None
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=steps.step,y=steps.roll_deg,mode="lines+markers",name="Roll wedge",
        line=dict(width=2.8,color="#2563EB"),marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=steps.step,y=steps.tilt_deg,mode="lines+markers",name="Tilt wedge",
        line=dict(width=2.8,color="#D97706"),marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=steps.step,y=steps.wedge_magnitude_deg,mode="lines",name="Wedge magnitude",
        line=dict(width=2,dash="dot",color="#0F766E")))
    fig.update_layout(template="plotly_white",height=440,margin=dict(l=55,r=25,t=55,b=55),
        title="Sequence-dependent dinucleotide wedge profile",font=dict(family="Inter, Arial",size=13),
        hovermode="x unified",legend=dict(orientation="h",y=1.12))
    fig.update_xaxes(title="Dinucleotide step",showgrid=False); fig.update_yaxes(title="Angle (degrees)",gridcolor="#E8EDF3",zeroline=True)
    return fig


def predicted_intrinsic_path(path: pd.DataFrame):
    if path is None or path.empty: return None
    fig=go.Figure()
    fig.add_trace(go.Scatter3d(x=path.x_A,y=path.y_A,z=path.z_A,mode="lines+markers",
        line=dict(width=7,color=path.base_pair_position,colorscale="Viridis",showscale=True,colorbar=dict(title="BP")),
        marker=dict(size=3,color=path.base_pair_position,colorscale="Viridis"),
        text=[f"Base pair {i}" for i in path.base_pair_position],hovertemplate="%{text}<br>(%{x:.2f}, %{y:.2f}, %{z:.2f}) Å<extra></extra>"))
    fig.update_layout(template="plotly_white",height=540,margin=dict(l=0,r=0,t=55,b=0),title="Predicted sequence-directed DNA axis trajectory",
        font=dict(family="Inter, Arial",size=13),scene=dict(xaxis_title="X (Å)",yaxis_title="Y (Å)",zaxis_title="Z (Å)",aspectmode="data",bgcolor="white"))
    return fig


def advanced_structure_3d(path: str, model: int = 1, flexibility: pd.DataFrame = None):
    """Interactive nucleotide-centre/base-normal 3D structural explorer."""
    from nustruct_core.structure import read_structure, nucleotides
    nts=nucleotides(read_structure(path,model=model))
    if not nts: return None
    rmsf_map={}
    if flexibility is not None and not flexibility.empty:
        for r in flexibility.itertuples(): rmsf_map[(r.chain,int(r.resseq),str(r.icode).strip(),r.resname)]=float(r.RMSF_A)
    fig=go.Figure(); chains=sorted({r.chain for r in nts}); palette=px.colors.qualitative.Safe
    for ci,ch in enumerate(chains):
        rr=[r for r in nts if r.chain==ch and "C1'" in r.atoms and r.o is not None]
        if not rr: continue
        c1=np.vstack([r.atoms["C1'"] for r in rr]); bases=np.vstack([r.o for r in rr])
        vals=[rmsf_map.get((r.chain,r.resseq,r.icode.strip(),r.resname),np.nan) for r in rr]
        fig.add_trace(go.Scatter3d(x=c1[:,0],y=c1[:,1],z=c1[:,2],mode="lines+markers",name=f"Chain {ch or '(blank)'} backbone",
            line=dict(width=7,color=palette[ci%len(palette)]),marker=dict(size=2),
            text=[f"{r.label} · {r.resname}" for r in rr],hovertemplate="%{text}<extra></extra>"))
        fig.add_trace(go.Scatter3d(x=bases[:,0],y=bases[:,1],z=bases[:,2],mode="markers",name=f"Chain {ch or '(blank)'} base centres",
            marker=dict(size=4,color=vals if np.isfinite(vals).any() else palette[ci%len(palette)],
                        colorscale="Viridis",showscale=bool(np.isfinite(vals).any()),colorbar=dict(title="RMSF (Å)") if np.isfinite(vals).any() else None),
            text=[f"{r.label} · {r.resname}" for r in rr],customdata=vals,
            hovertemplate="%{text}<br>RMSF %{customdata:.3f} Å<extra></extra>"))
        # Short normal vectors are drawn as a single disconnected line trace.
        xs=[];ys=[];zs=[]
        for r in rr:
            if r.R is None: continue
            a=np.asarray(r.o,float); b=a+4.0*np.asarray(r.R[:,2],float)
            xs.extend([a[0],b[0],None]); ys.extend([a[1],b[1],None]); zs.extend([a[2],b[2],None])
        if xs:
            fig.add_trace(go.Scatter3d(x=xs,y=ys,z=zs,mode="lines",name=f"Chain {ch or '(blank)'} base normals",
                line=dict(width=2,color=palette[ci%len(palette)]),hoverinfo="skip",showlegend=True))
    fig.update_layout(template="plotly_white",height=680,margin=dict(l=0,r=0,t=55,b=0),title="NASTr · interactive DNA structural explorer",
        font=dict(family="Inter, Arial",size=13),legend=dict(orientation="h",y=1.04),
        scene=dict(xaxis_title="X (Å)",yaxis_title="Y (Å)",zaxis_title="Z (Å)",aspectmode="data",bgcolor="#FBFCFE",
                   xaxis=dict(showbackground=False,gridcolor="#E7ECF2"),yaxis=dict(showbackground=False,gridcolor="#E7ECF2"),zaxis=dict(showbackground=False,gridcolor="#E7ECF2")))
    return fig


def stiffness_matrix_heatmap(matrix: pd.DataFrame):
    if matrix is None or matrix.empty: return None
    fig=go.Figure(go.Heatmap(z=matrix.to_numpy(float),x=list(matrix.columns),y=list(matrix.index),
        colorscale="Viridis",colorbar=dict(title="kcal mol⁻¹ / mixed-unit²"),
        hovertemplate="%{y} × %{x}<br>%{z:.4g}<extra></extra>"))
    fig.update_layout(template="plotly_white",height=470,margin=dict(l=70,r=30,t=55,b=60),title="Effective harmonic stiffness matrix",
        font=dict(family="Inter, Arial",size=13),xaxis_title="Deformation coordinate",yaxis_title="Deformation coordinate")
    return fig


def reference_frame_explorer(frame_tables: dict, engine: str, selected_level: int = 1,
                             axis_length: float = 3.0, show_all_frames: bool = True):
    """Render exported base-pair reference frames as inspectable 3D triads.

    Axes are columns of the exported basis matrix and are expressed in the
    laboratory coordinate system. Non-SO(3) NUPARM axes are drawn verbatim;
    they are never normalised or orthogonalised for display.
    """
    frames = frame_tables.get("reference_frames") if frame_tables else None
    if frames is None or frames.empty:
        return None
    data = frames[frames["engine"] == engine].sort_values("level")
    if data.empty:
        return None
    selected = data[data["level"] == selected_level]
    if selected.empty:
        selected = data.iloc[[0]]
    chosen = selected.iloc[0]
    fig = go.Figure()
    origins = data[["origin_x_A", "origin_y_A", "origin_z_A"]].to_numpy(float)
    fig.add_trace(go.Scatter3d(x=origins[:, 0], y=origins[:, 1], z=origins[:, 2],
        mode="lines+markers", name="Base-pair frame origins",
        line=dict(color="#64748B", width=5), marker=dict(size=3, color="#64748B"),
        text=[f"{engine} · base pair {int(v)}" for v in data.level],
        hovertemplate="%{text}<br>Origin (%{x:.3f}, %{y:.3f}, %{z:.3f}) Å<extra></extra>"))
    palette = {"x": "#DC2626", "y": "#16A34A", "z": "#2563EB"}
    rows = data.iterrows() if show_all_frames else [(chosen.name, chosen)]
    for _, row in rows:
        origin = np.array([row.origin_x_A, row.origin_y_A, row.origin_z_A], float)
        active = int(row.level) == int(chosen.level)
        width = 7 if active else 3
        for axis in "xyz":
            vec = np.array([row[f"{axis}_x"], row[f"{axis}_y"], row[f"{axis}_z"]], float)
            end = origin + axis_length * vec
            fig.add_trace(go.Scatter3d(x=[origin[0], end[0]], y=[origin[1], end[1]], z=[origin[2], end[2]],
                mode="lines+markers", name=f"{axis.upper()} axis" if active else f"{axis.upper()} axis (other frames)",
                legendgroup=f"axis_{axis}", showlegend=active,
                line=dict(color=palette[axis], width=width), marker=dict(size=[0, 3]),
                text=[f"BP {int(row.level)} {axis.upper()} origin", f"BP {int(row.level)} {axis.upper()} endpoint"],
                hovertemplate="%{text}<br>(%{x:.3f}, %{y:.3f}, %{z:.3f}) Å<extra></extra>"))
    fig.update_layout(template="plotly_white", height=650,
        title=f"{engine} · base-pair reference frames (BP {int(chosen.level)} selected)",
        margin=dict(l=0, r=0, t=55, b=0), font=dict(family="Inter, Arial", size=12),
        legend=dict(orientation="h", y=1.03),
        scene=dict(xaxis_title="X (Å)", yaxis_title="Y (Å)", zaxis_title="Z (Å)",
                   aspectmode="data", bgcolor="#FBFCFE"))
    return fig


def frame_transform_report(frame_tables: dict, engine: str, step: int):
    """Return selected adjacent-frame transform row, or None if unavailable."""
    transforms = frame_tables.get("frame_transforms") if frame_tables else None
    if transforms is None or transforms.empty:
        return None
    hit = transforms[(transforms.engine == engine) & (transforms.step == step)]
    return None if hit.empty else hit.iloc[0]


# ---------------------------------------------------------------------------
# Studio v1.0 Publication-Grade Scientific Figures (Colorblind-Safe)
# ---------------------------------------------------------------------------
import numpy as _np
import plotly.graph_objects as _go
from plotly.subplots import make_subplots as _make_subplots

_STUDIO_FONT = "Inter, Plus Jakarta Sans, Segoe UI, Arial, sans-serif"


def _polish(fig: _go.Figure, title: str, height: int = 390) -> _go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, family=_STUDIO_FONT, color="#0F172A")),
        template="plotly_white",
        font=dict(family=_STUDIO_FONT, size=12, color="#1E293B"),
        height=height,
        margin=dict(l=52, r=28, t=54, b=46),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig


def strain_decomposition_figure(strain_df: pd.DataFrame) -> _go.Figure:
    """Stacked bar plot of mode-decomposed elastic strain energy (kBT) per step."""
    fig = _go.Figure()
    if strain_df is None or strain_df.empty:
        return _polish(fig, "Elastic Strain Energy (insufficient valid steps)")
    x = strain_df["step"].astype(str) + " (" + strain_df["name"].astype(str) + ")"
    modes = [
        ("u_axial_rise_kBT", "Axial / Rise", "#2563EB"),
        ("u_bend_roll_tilt_kBT", "Bending (Roll/Tilt)", "#EA580C"),
        ("u_twist_kBT", "Twist", "#059669"),
        ("u_shift_slide_kBT", "Shift / Slide", "#7C3AED"),
    ]
    for col, label, color in modes:
        if col in strain_df.columns:
            fig.add_trace(_go.Bar(x=x, y=strain_df[col], name=label, marker_color=color))
    fig.update_layout(barmode="stack", yaxis_title="Elastic Energy ΔU (kBT)", xaxis_title="Base-Pair Step")
    return _polish(fig, "Mode-Decomposed Elastic Frustration Energy (ΔU in kBT)", height=410)


def groove_dual_figure(grooves_df: pd.DataFrame) -> _go.Figure:
    """Dual-panel Curves+ groove width and depth profile along the helix."""
    fig = _make_subplots(rows=1, cols=2, subplot_titles=("Groove Width (Å)", "Groove Depth (Å)"))
    if grooves_df is None or grooves_df.empty:
        return _polish(fig, "Groove Geometry")
    x = grooves_df["level"]
    for col, label, color, dash in [
        ("Curves+ minor W", "Minor W (Curves+)", "#2563EB", "solid"),
        ("Curves+ major W", "Major W (Curves+)", "#DC2626", "solid"),
        ("minor_PP-5.8", "Minor P-P−5.8", "#60A5FA", "dot"),
        ("major_PP-5.8", "Major P-P−5.8", "#F87171", "dot"),
    ]:
        if col in grooves_df.columns:
            fig.add_trace(_go.Scatter(x=x, y=grooves_df[col], name=label, mode="lines+markers",
                                      line=dict(color=color, dash=dash, width=2.2)), row=1, col=1)
    for col, label, color in [
        ("Curves+ minor D", "Minor Depth", "#0284C7"),
        ("Curves+ major D", "Major Depth", "#B91C1C"),
    ]:
        if col in grooves_df.columns:
            fig.add_trace(_go.Scatter(x=x, y=grooves_df[col], name=label, mode="lines+markers",
                                      line=dict(color=color, width=2.2)), row=1, col=2)
    fig.update_xaxes(title_text="Helical Level")
    fig.update_yaxes(title_text="Distance (Å)", row=1, col=1)
    return _polish(fig, "Major & Minor Groove Width / Depth Profiles", height=400)


def kink_bend_figure(step_audit_df: pd.DataFrame, kink_cutoff_deg: float = 22.0) -> _go.Figure:
    """Step-wise inter-bp-normal bend angle with Huber kink cutoff line."""
    fig = _go.Figure()
    if step_audit_df is None or step_audit_df.empty:
        return _polish(fig, "Local Bending & Kink Profile")
    y = step_audit_df["bend_angle_deg"]
    colors = ["#DC2626" if (v >= kink_cutoff_deg) else "#0D9488" for v in y]
    fig.add_trace(_go.Bar(x=step_audit_df["step"], y=y, marker_color=colors, name="Step bend (°)"))
    fig.add_hline(y=kink_cutoff_deg, line_dash="dash", line_color="#DC2626", annotation_text=f"Kink threshold ({kink_cutoff_deg:.0f}°)")
    fig.update_layout(xaxis_title="Step Index", yaxis_title="Bend Angle (°)")
    return _polish(fig, "Local Helical Bend Angle & Kink Detection", height=360)


def epistemic_uncertainty_figure(epistemic_df: pd.DataFrame) -> _go.Figure:
    """Per-residue Tsukuba fit RMSD and mean crystallographic B-factor."""
    fig = _make_subplots(rows=1, cols=2, subplot_titles=("Ring-Fit RMSD (Å)", "Mean B-Factor (Å²)"))
    if epistemic_df is None or epistemic_df.empty:
        return _polish(fig, "Epistemic Coordinate Quality")
    fig.add_trace(_go.Bar(x=epistemic_df["res_id"], y=epistemic_df["fit_rmsd_A"],
                          marker_color=["#DC2626" if r > 0.28 else "#2563EB" for r in epistemic_df["fit_rmsd_A"]],
                          name="Fit RMSD"), row=1, col=1)
    fig.add_hline(y=0.28, line_dash="dash", line_color="#DC2626", row=1, col=1)
    if "mean_B_A2" in epistemic_df.columns and epistemic_df["mean_B_A2"].notna().any():
        fig.add_trace(_go.Scatter(x=epistemic_df["res_id"], y=epistemic_df["mean_B_A2"],
                                  mode="lines+markers", line=dict(color="#D97706", width=2),
                                  name="Mean B-factor"), row=1, col=2)
    fig.update_xaxes(tickangle=45, tickfont=dict(size=9))
    return _polish(fig, "Epistemic Frame Quality & Crystallographic B-Factors", height=390)


def tetranucleotide_rise_figure(tetra_df: pd.DataFrame) -> _go.Figure:
    """Mean Rise & flexibility stratified by flanking tetranucleotide X[YZ]W."""
    fig = _go.Figure()
    if tetra_df is None or tetra_df.empty:
        return _polish(fig, "Tetranucleotide Rise Profile (need internal 4-mers)")
    fig.add_trace(_go.Bar(
        x=tetra_df["tetranucleotide"], y=tetra_df["mean_rise_A"],
        error_y=dict(type="data", array=tetra_df["sigma_rise_A"].fillna(0.0).tolist(), visible=True),
        marker_color="#1D4ED8", name="Mean Rise ± σ (Å)",
    ))
    fig.update_layout(xaxis_title="Tetranucleotide X[YZ]W", yaxis_title="Rise (Å)")
    return _polish(fig, "Tetranucleotide-Stratified Axial Rise & Fluctuation (σ)", height=390)


def cdi_heatmap_figure(cdi_df: pd.DataFrame) -> _go.Figure:
    """Heatmap of Convention Disagreement Index (MAE) across tool comparisons."""
    fig = _go.Figure()
    if cdi_df is None or cdi_df.empty:
        return _polish(fig, "Convention Disagreement Index (CDI)")
    piv = cdi_df.pivot(index="comparison", columns="parameter", values="MAE")
    fig.add_trace(_go.Heatmap(
        z=piv.values, x=list(piv.columns), y=list(piv.index),
        colorscale="YlOrRd", text=_np.round(piv.values, 2), texttemplate="%{text}",
        colorbar=dict(title="MAE"),
    ))
    return _polish(fig, "Convention Disagreement Index — MAE (Å for translations, ° for angles)", height=320)


def backbone_bibii_figure(bb_df: pd.DataFrame) -> _go.Figure:
    """Pseudorotation phase vs (epsilon - zeta) highlighting BI/BII & pucker zones."""
    fig = _go.Figure()
    if bb_df is None or bb_df.empty or "Phase" not in bb_df.columns or "Eps-Zeta" not in bb_df.columns:
        return _polish(fig, "Backbone BI/BII vs Sugar Pseudorotation")
    for state, color in [("BI", "#059669"), ("BII", "#DC2626"), ("NA", "#94A3B8")]:
        sub = bb_df[bb_df["BI/BII"] == state]
        if not sub.empty:
            fig.add_trace(_go.Scatter(
                x=sub["Phase"], y=sub["Eps-Zeta"], mode="markers",
                name=state, text=sub["base"].astype(str) + " (" + sub["strand"].astype(str) + ")",
                marker=dict(size=10, color=color, line=dict(color="white", width=1)),
            ))
    fig.add_hline(y=0.0, line_dash="dash", line_color="#475569", annotation_text="BI (≤0) / BII (>0)")
    fig.update_layout(xaxis_title="Sugar Pseudorotation Phase P (°)", yaxis_title="ε − ζ (°)")
    return _polish(fig, "Sugar Pucker Phase vs Backbone BI / BII Substates", height=380)


def parameter_atlas_sunburst() -> _go.Figure:
    """Interactive radial sunburst mirror of the NASTr ChimeraX Studio Parameter Atlas."""
    data = [
        ("Base-Pair Geometry", "3DNA · Curves+ · NUPARM", "#1D4ED8", [
            "Shear · Stretch · Stagger (Å)", "Buckle · Propeller · Opening (°)",
            "C1′–C1′ · C8–C6 Dist. (Å)", "OpenAn · λ₁, λ₂ (°)", "Base-Local (BL) 6-Params",
        ]),
        ("Base-Step Geometry", "Lie SO(3) · 3 Engines", "#0F766E", [
            "Shift · Slide · Rise (Å)", "Tilt · Roll · Twist (°)",
            "NUPARM Cup (°)", "Bend Angle · Handedness", "Splayed-Apart Flag",
        ]),
        ("Helical & Axis", "Tikhonov Screw Axis", "#4338CA", [
            "h-Rise (Å) · h-Twist (°)", "X-disp · Y-disp (Å)",
            "Inclination · Tip (°)", "Curves+ Ax-bend (°)", "NUPARM Global · Cond. Flag",
        ]),
        ("Groove Geometry", "Spline (W,D) & P–P", "#B45309", [
            "Minor Width (Curves+, Å)", "Minor Depth (Curves+, Å)",
            "Major Width (Curves+, Å)", "Major Depth (Curves+, Å)", "P–P & Refined (−5.8 Å)",
        ]),
        ("Backbone & Sugar", "IUPAC · Fourier Pucker", "#6D28D9", [
            "α · β · γ · δ Torsions (°)", "ε · ζ · Glycosidic χ (°)",
            "ε − ζ · BI / BII Substate", "Phase P (°) · Amp. τₘ (°)", "10-Class Sugar Pucker",
        ]),
        ("Mechanics & Stress", "ΔU (kBT) · 4-mer · BMHT", "#B91C1C", [
            "Elastic Strain ΔU (kBT)", "Axial · Bend · Twist · S/S",
            "Non-Harmonic Guard (dₘ)", "4-mer Rise · σ · k_rise", "RMSF · 6×6 K · BMHT Wedge",
        ]),
        ("Non-B & Topology", "G4/I4 · i-Motif · Gauss", "#047857", [
            "G4 / I4 Quartets (RMSD)", "Tetrad Rise · Diag. Span",
            "C:C+ i-Motif (N3···N3)", "Kinks (MAD) · Triplex", "Writhe Wr · Tw · Lk",
        ]),
        ("Epistemic & Audit", "Kabsch Fit · CDI · SE(3)", "#0369A1", [
            "B-Factor W. Kabsch Fit", "Ring RMSD · σ_origin (Å)",
            "Modified Bases (796 Map)", "CDI: MAE · Bias · RMSE · r", "Reorient +Z · .mvsj Export",
        ]),
    ]
    ids, labels, parents, colors = ["NASTr"], ["NASTr<br>Parameter Atlas"], [""], ["#0F172A"]
    for dom, meth, col, items in data:
        ids.append(dom); labels.append(dom); parents.append("NASTr"); colors.append(col)
        m_id = f"{dom}::{meth}"
        ids.append(m_id); labels.append(meth); parents.append(dom); colors.append(col)
        for it in items:
            ids.append(f"{dom}::{it}"); labels.append(it); parents.append(m_id); colors.append(col)
    fig = _go.Figure(_go.Sunburst(
        ids=ids, labels=labels, parents=parents,
        marker=dict(colors=colors, line=dict(color="#FFFFFF", width=1.6)),
        branchvalues="remainder", maxdepth=3, insidetextorientation="radial",
        hovertemplate="<b>%{label}</b><extra>%{parent}</extra>",
    ))
    fig.update_layout(
        margin=dict(l=8, r=8, t=34, b=8), height=560,
        title=dict(text="Interactive Parameter Atlas (click any domain to zoom)", x=0.5, font=dict(size=14, family=_STUDIO_FONT, color="#0F172A")),
        paper_bgcolor="#F8FAFC",
    )
    return fig
