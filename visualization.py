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
