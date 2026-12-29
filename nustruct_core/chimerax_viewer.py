"""ChimeraX-standard interactive WebGL 3D viewer & MolViewSpec (.mvsj) exporter.

Primary interactive viewer: 3Dmol.js 2.5.5 (BSD-3, fast CDN ~155 kB gz)
  - 4 ChimeraX-inspired studio presets with outline silhouettes & depth cueing
  - Oriented 3D rectangular base-pair slabs built from exact Tsukuba frame matrices
  - Continuous helical axis tube colored by elastic strain (dU kBT) or bend angle
  - G/I-quadruplex translucent quartet discs, kink highlight rings, metal spheres
  - Floating HUD toolbar: Reset, Align +Z, Side, Top, Spin, Ortho/Persp,
    Slabs / Axis / Surface / Kinks toggles, and 2x PNG snapshot export.

Secondary reproducible viewer/export: Mol* 5.12.0 + MolViewSpec (.mvsj JSON, MIT).
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from config import CHIMERAX_PRESETS


def _hex_from_scalar(val: float, vmin: float, vmax: float, palette: str = "strain") -> str:
    if not np.isfinite(val):
        return "#94A3B8"
    t = max(0.0, min(1.0, (val - vmin) / max(vmax - vmin, 1e-9)))
    if palette == "strain":
        # Blue -> Soft Gold -> Crimson (colorblind-aware diverging)
        if t < 0.5:
            u = t * 2.0
            r = int(37 + u * (245 - 37))
            g = int(99 + u * (158 - 99))
            b = int(235 + u * (11 - 235))
        else:
            u = (t - 0.5) * 2.0
            r = int(245 + u * (220 - 245))
            g = int(158 + u * (38 - 158))
            b = int(11 + u * (38 - 11))
    else:
        # Uncertainty: Teal -> Amber -> Magenta
        if t < 0.5:
            u = t * 2.0
            r = int(13 + u * (245 - 13))
            g = int(148 + u * (158 - 148))
            b = int(136 + u * (11 - 136))
        else:
            u = (t - 0.5) * 2.0
            r = int(245 + u * (190 - 245))
            g = int(158 + u * (24 - 158))
            b = int(11 + u * (93 - 11))
    return f"#{r:02x}{g:02x}{b:02x}"


def _box_mesh_from_frame(
    origin: np.ndarray,
    R: np.ndarray,
    half_extents: Tuple[float, float, float] = (2.2, 5.2, 0.22),
) -> Dict[str, List[float]]:
    """Builds oriented 3D rectangular slab mesh vertices, normals & triangles."""
    hx, hy, hz = half_extents
    local_verts = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ], dtype=np.float64)
    # 6 faces -> 24 unshared vertices for crisp flat shading!
    faces_idx = [
        (0, 3, 2, 1, [0, 0, -1]),  # bottom
        (4, 5, 6, 7, [0, 0,  1]),  # top
        (0, 1, 5, 4, [0, -1, 0]),  # -y
        (2, 3, 7, 6, [0,  1, 0]),  # +y
        (1, 2, 6, 5, [1,  0, 0]),  # +x (major groove face)
        (3, 0, 4, 7, [-1, 0, 0]),  # -x (minor groove face)
    ]
    verts, norms, tris = [], [], []
    for a, b, c, d, nloc in faces_idx:
        base_i = len(verts)
        nw = R @ np.array(nloc, dtype=np.float64)
        for idx in (a, b, c, d):
            pw = origin + R @ local_verts[idx]
            verts.append([round(float(pw[0]), 3), round(float(pw[1]), 3), round(float(pw[2]), 3)])
            norms.append([round(float(nw[0]), 3), round(float(nw[1]), 3), round(float(nw[2]), 3)])
        tris.extend([base_i, base_i + 1, base_i + 2, base_i, base_i + 2, base_i + 3])
    return {"vertices": verts, "normals": norms, "faces": tris}


def build_scene_primitives(
    ref_frames_df: Optional[pd.DataFrame] = None,
    axis_points: Optional[np.ndarray] = None,
    strain_df: Optional[pd.DataFrame] = None,
    epistemic_df: Optional[pd.DataFrame] = None,
    quartet_df: Optional[pd.DataFrame] = None,
    kink_steps: Optional[Sequence[int]] = None,
    color_mode: str = "Base Identity",
    engine: str = "3DNA",
) -> Dict[str, object]:
    """Serializes validated scientific 3D overlays (slabs, axis segments, kinks, quartets)."""
    slabs = []
    axis_segs = []
    kink_markers = []
    quartet_discs = []
    kset = set(kink_steps or [])

    if ref_frames_df is not None and not ref_frames_df.empty:
        sub = ref_frames_df[ref_frames_df["engine"] == engine]
        if sub.empty:
            sub = ref_frames_df
        sub = sub.sort_values("level").reset_index(drop=True)
        strain_map = {}
        if strain_df is not None and not strain_df.empty and "delta_U_kBT" in strain_df.columns:
            for _, sr in strain_df.iterrows():
                if np.isfinite(sr["delta_U_kBT"]):
                    strain_map[int(sr["step"])] = float(sr["delta_U_kBT"])
        smax = max(max(strain_map.values(), default=4.0), 4.0)

        origins = []
        for idx, row in sub.iterrows():
            o = np.array([row["origin_x_A"], row["origin_y_A"], row["origin_z_A"]], dtype=np.float64)
            R = np.array([[row["R11"], row["R12"], row["R13"]],
                          [row["R21"], row["R22"], row["R23"]],
                          [row["R31"], row["R32"], row["R33"]]], dtype=np.float64)
            origins.append(o)
            lvl = int(row["level"])
            mesh = _box_mesh_from_frame(o, R, half_extents=(2.05, 5.15, 0.24))
            if color_mode == "Elastic Strain (kBT)":
                sval = strain_map.get(lvl, strain_map.get(max(1, lvl - 1), np.nan))
                col = _hex_from_scalar(sval, 0.0, smax, "strain")
                label = f"BP {lvl} | ΔU={sval:.2f} kBT" if np.isfinite(sval) else f"BP {lvl}"
            elif color_mode == "Epistemic Uncertainty":
                if epistemic_df is not None and not epistemic_df.empty:
                    bmed = float(np.nanmedian(epistemic_df["fit_rmsd_A"]))
                    col = _hex_from_scalar(bmed, 0.0, 0.35, "uncertainty")
                else:
                    col = "#0EA5E9"
                label = f"BP {lvl}"
            else:
                col = "#2563EB" if (lvl % 2 == 0) else "#0D9488"
                label = f"BP {lvl}"
            slabs.append({"level": lvl, "color": col, "opacity": 0.78, "label": label, **mesh})

            if lvl in kset:
                kink_markers.append({
                    "step": lvl,
                    "x": round(float(o[0]), 3), "y": round(float(o[1]), 3), "z": round(float(o[2]), 3),
                })

        # Axis tube segments: prefer Curves+ curvilinear axis_points when available
        pts = np.asarray(axis_points, dtype=np.float64) if (axis_points is not None and len(axis_points) >= 2) else np.stack(origins, axis=0)
        for i in range(len(pts) - 1):
            p1, p2 = pts[i], pts[i + 1]
            if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
                continue
            step_num = i + 1
            if step_num in kset:
                seg_col = "#EF4444"
            elif step_num in strain_map:
                seg_col = _hex_from_scalar(strain_map[step_num], 0.0, smax, "strain")
            else:
                seg_col = "#F59E0B"
            axis_segs.append({
                "p1": [round(float(v), 3) for v in p1],
                "p2": [round(float(v), 3) for v in p2],
                "color": seg_col,
                "radius": 0.55 if step_num in kset else 0.38,
            })

    if quartet_df is not None and not quartet_df.empty:
        for _, qr in quartet_df.iterrows():
            quartet_discs.append({
                "quartet": int(qr["quartet"]),
                "x": round(float(qr["cx"]), 3),
                "y": round(float(qr["cy"]), 3),
                "z": round(float(qr["cz"]), 3),
                "radius": round(float(qr["diagonal_span_A"]) * 0.42, 2),
                "label": f"Q{int(qr['quartet'])} (RMSD {qr['planarity_rmsd_A']:.2f} Å)",
            })

    return {
        "slabs": slabs,
        "axis_segs": axis_segs,
        "kink_markers": kink_markers,
        "quartet_discs": quartet_discs,
    }


def build_chimerax_3dmol_html(
    coord_text: str,
    fmt: str = "pdb",
    preset_name: str = "ChimeraX Studio Light",
    primitives: Optional[Dict[str, object]] = None,
    height_px: int = 580,
    show_slabs: bool = True,
    show_axis: bool = True,
    show_surface: bool = False,
    show_sticks: bool = False,
    show_kinks: bool = True,
    show_quartets: bool = True,
    color_mode: str = "Base Identity",
) -> str:
    """Generates a self-contained HTML5 WebGL viewer using pinned 3Dmol.js 2.5.5."""
    preset = CHIMERAX_PRESETS.get(preset_name, CHIMERAX_PRESETS["ChimeraX Studio Light"])
    prims = primitives or {"slabs": [], "axis_segs": [], "kink_markers": [], "quartet_discs": []}

    payload = json.dumps({
        "coord": coord_text,
        "fmt": "cif" if fmt.lower() in ("cif", "mmcif") else "pdb",
        "preset": preset,
        "prims": prims,
        "init": {
            "slabs": show_slabs,
            "axis": show_axis,
            "surface": show_surface,
            "sticks": show_sticks,
            "kinks": show_kinks,
            "quartets": show_quartets,
            "color_mode": color_mode,
        },
    })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0; padding: 0; width: 100%; height: {height_px}px;
    overflow: hidden; background: {preset["bg"]};
    font-family: Inter, 'Segoe UI', system-ui, sans-serif;
  }}
  #viewer {{
    width: 100%; height: 100%; position: relative;
  }}
  .hud {{
    position: absolute; top: 12px; left: 12px; z-index: 20;
    display: flex; flex-wrap: wrap; gap: 6px; max-width: calc(100% - 24px);
    background: {preset["hud_bg"]}; color: {preset["hud_fg"]};
    backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(148,163,184,0.32); border-radius: 12px;
    padding: 6px 10px; box-shadow: 0 8px 24px rgba(15,23,42,0.14);
    align-items: center;
  }}
  .hud button {{
    background: transparent; color: {preset["hud_fg"]};
    border: 1px solid rgba(148,163,184,0.35); border-radius: 8px;
    padding: 4px 9px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    transition: all 0.14s ease;
  }}
  .hud button:hover {{ background: rgba(37,99,235,0.16); border-color: #2563EB; }}
  .hud button.active {{ background: #2563EB; color: #FFFFFF; border-color: #2563EB; }}
  .badge {{
    position: absolute; bottom: 10px; right: 12px; z-index: 18;
    background: {preset["hud_bg"]}; color: {preset["hud_fg"]};
    border: 1px solid rgba(148,163,184,0.28); border-radius: 10px;
    padding: 5px 10px; font-size: 11px; opacity: 0.9;
  }}
  .info-card {{
    position: absolute; bottom: 10px; left: 12px; z-index: 18;
    background: {preset["hud_bg"]}; color: {preset["hud_fg"]};
    border: 1px solid rgba(148,163,184,0.28); border-radius: 10px;
    padding: 5px 11px; font-size: 11.5px; min-height: 18px;
  }}
  #fallback {{
    display: none; padding: 28px; color: {preset["hud_fg"]}; font-size: 13px;
  }}
</style>
<script src="https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js"></script>
</head>
<body>
<div id="viewer">
  <div class="hud" id="hud">
    <button onclick="resetView()">Reset</button>
    <button onclick="setCam('z')">+Z End</button>
    <button onclick="setCam('side')">Side</button>
    <button onclick="setCam('top')">Top</button>
    <button id="btn-spin" onclick="toggleSpin()">Spin</button>
    <button id="btn-ortho" onclick="toggleOrtho()">Ortho</button>
    <button id="btn-slabs" onclick="toggleLayer('slabs')">Base Slabs</button>
    <button id="btn-axis" onclick="toggleLayer('axis')">Helix Axis</button>
    <button id="btn-sticks" onclick="toggleLayer('sticks')">Sticks</button>
    <button id="btn-surface" onclick="toggleLayer('surface')">Surface</button>
    <button id="btn-kinks" onclick="toggleLayer('kinks')">Kinks</button>
    <button onclick="savePNG()">PNG 2×</button>
  </div>
  <div class="info-card" id="info">Click any atom to inspect residue, chain &amp; B-factor · Drag to orbit · Scroll to zoom</div>
  <div class="badge">3Dmol.js 2.5.5 · {preset_name}</div>
  <div id="fallback">Unable to load 3Dmol.js CDN in offline mode. Switch to the <b>Offline Plotly 3D</b> option in the sidebar.</div>
</div>

<script>
const DATA = {payload};
const state = Object.assign({{}}, DATA.init, {{ spin: false, ortho: false }});
let viewer = null;
let surfObj = null;
const shapeHandles = {{ slabs: [], axis: [], kinks: [], quartets: [] }};

function buildBaseStyle() {{
  const p = DATA.preset;
  const nucRes = ['A','C','G','T','U','DA','DC','DG','DT','DU','RA','RC','RG','RU','I','DI','5MC','5CM','M6A','8OG','PSU'];
  const protSel = {{ not: {{ resn: nucRes.concat(['HOH','WAT','DOD']) }}, hetflag: false }};
  const naSel = {{ resn: nucRes }};
  const ionSel = {{ resn: ['MG','MN','ZN','CA','NA','K','CL','CO','FE'] }};

  viewer.setStyle({{}}, {{}});
  // Protein partner: soft ChimeraX-style translucent cartoon
  viewer.setStyle(protSel, {{ cartoon: {{ color: p.prot_color, opacity: p.prot_opacity, thickness: 0.45, arrows: true }} }});

  // Nucleic acid backbone
  if (state.color_mode === 'Epistemic Uncertainty') {{
    viewer.setStyle(naSel, {{
      cartoon: {{ colorscheme: {{ prop: 'b', gradient: 'roygb', min: 10, max: 80 }}, thickness: 0.52, style: 'oval' }}
    }});
  }} else {{
    viewer.setStyle(naSel, {{
      cartoon: {{ color: p.dna_backbone_a, thickness: 0.52, style: 'oval' }}
    }});
    viewer.setStyle({{ resn: ['DA','A','RA'] }}, {{ cartoon: {{ color: '#E69F00', thickness: 0.50 }} }});
    viewer.setStyle({{ resn: ['DT','T','DU','U','RU'] }}, {{ cartoon: {{ color: '#56B4E9', thickness: 0.50 }} }});
    viewer.setStyle({{ resn: ['DG','G','RG','DI','I'] }}, {{ cartoon: {{ color: '#009E73', thickness: 0.50 }} }});
    viewer.setStyle({{ resn: ['DC','C','RC'] }}, {{ cartoon: {{ color: '#CC79A7', thickness: 0.50 }} }});
    viewer.setStyle({{ resn: ['5MC','5CM','M6A','8OG','PSU','OMG','OMC','5MU','2MG'] }}, {{
      cartoon: {{ color: '#F59E0B', thickness: 0.62 }},
      stick: {{ colorscheme: 'default', radius: 0.19 }}
    }});
  }}

  if (state.sticks) {{
    viewer.addStyle(naSel, {{ stick: {{ radius: 0.14, colorscheme: 'Jmol', opacity: 0.92 }} }});
  }}

  // Metal ions as metallic spheres
  viewer.setStyle(ionSel, {{ sphere: {{ scale: 0.48, colorscheme: 'Jmol' }} }});
}}

function drawCustomLayers() {{
  // Remove previous custom shapes safely
  Object.keys(shapeHandles).forEach(k => {{
    shapeHandles[k].forEach(h => {{ try {{ viewer.removeShape(h); }} catch(e) {{}} }});
    shapeHandles[k] = [];
  }});

  if (state.slabs) {{
    (DATA.prims.slabs || []).forEach(s => {{
      const h = viewer.addCustom({{
        vertexArr: s.vertices.map(v => ({{ x: v[0], y: v[1], z: v[2] }})),
        normalArr: s.normals.map(n => ({{ x: n[0], y: n[1], z: n[2] }})),
        faceArr: s.faces,
        color: s.color,
        opacity: s.opacity,
      }});
      shapeHandles.slabs.push(h);
    }});
  }}

  if (state.axis) {{
    (DATA.prims.axis_segs || []).forEach(seg => {{
      const h = viewer.addCylinder({{
        start: {{ x: seg.p1[0], y: seg.p1[1], z: seg.p1[2] }},
        end: {{ x: seg.p2[0], y: seg.p2[1], z: seg.p2[2] }},
        radius: seg.radius,
        color: seg.color,
        fromCap: 1, toCap: 1,
      }});
      shapeHandles.axis.push(h);
    }});
  }}

  if (state.kinks) {{
    (DATA.prims.kink_markers || []).forEach(km => {{
      const h = viewer.addSphere({{
        center: {{ x: km.x, y: km.y, z: km.z }},
        radius: 1.9, color: '#EF4444', opacity: 0.42,
      }});
      shapeHandles.kinks.push(h);
    }});
  }}

  if (state.quartets) {{
    (DATA.prims.quartet_discs || []).forEach(qd => {{
      const h = viewer.addSphere({{
        center: {{ x: qd.x, y: qd.y, z: qd.z }},
        radius: qd.radius, color: '#10B981', opacity: 0.28,
      }});
      shapeHandles.quartets.push(h);
    }});
  }}
}}

function syncSurface() {{
  if (surfObj !== null) {{
    try {{ viewer.removeSurface(surfObj); }} catch(e) {{}}
    surfObj = null;
  }}
  if (state.surface) {{
    const p = DATA.preset;
    surfObj = viewer.addSurface($3Dmol.SurfaceType.VDW, {{
      opacity: p.surf_opacity, color: p.prot_color,
    }}, {{ hetflag: false }});
  }}
}}

function syncButtons() {{
  ['spin','ortho','slabs','axis','sticks','surface','kinks'].forEach(k => {{
    const el = document.getElementById('btn-' + k);
    if (el) el.classList.toggle('active', !!state[k]);
  }});
}}

function toggleLayer(k) {{
  state[k] = !state[k];
  if (k === 'sticks') buildBaseStyle();
  if (k === 'surface') syncSurface();
  drawCustomLayers();
  syncButtons();
  viewer.render();
}}
function toggleSpin() {{ state.spin = !state.spin; viewer.spin(state.spin ? 'y' : false, 0.45); syncButtons(); }}
function toggleOrtho() {{
  state.ortho = !state.ortho;
  viewer.setCameraParameters({{ projection: state.ortho ? 'orthographic' : 'perspective' }});
  syncButtons(); viewer.render();
}}
function resetView() {{ viewer.zoomTo(); viewer.render(); }}
function setCam(mode) {{
  viewer.zoomTo();
  if (mode === 'z') viewer.rotate(0, 'x');
  else if (mode === 'side') viewer.rotate(90, 'y');
  else if (mode === 'top') viewer.rotate(90, 'x');
  viewer.render();
}}
function savePNG() {{
  const uri = viewer.pngURI();
  const a = document.createElement('a');
  a.href = uri; a.download = 'NASTr_ChimeraX_render.png'; a.click();
}}

function init() {{
  if (typeof $3Dmol === 'undefined') {{
    document.getElementById('fallback').style.display = 'block';
    return;
  }}
  viewer = $3Dmol.createViewer('viewer', {{
    backgroundColor: DATA.preset.bg,
    antialias: true,
    outline: DATA.preset.outline,
  }});
  if (DATA.preset.fog) {{
    viewer.setFog(true);
  }}
  viewer.addModel(DATA.coord, DATA.fmt);
  buildBaseStyle();
  drawCustomLayers();
  syncSurface();
  viewer.setClickable({{}}, true, function(atom) {{
    if (!atom) return;
    const bstr = (atom.b !== undefined && atom.b !== null) ? atom.b.toFixed(1) + ' Å²' : 'n/a';
    document.getElementById('info').innerHTML =
      '<b>' + atom.chain + ':' + atom.resn + atom.resi + '</b> · atom <b>' + atom.atom +
      '</b> · B-factor: <b>' + bstr + '</b> · (' + atom.x.toFixed(2) + ', ' + atom.y.toFixed(2) + ', ' + atom.z.toFixed(2) + ') Å';
  }});
  viewer.zoomTo();
  syncButtons();
  viewer.render();
}}
window.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>
"""
    return html


def build_molviewspec_json(
    pdb_id_or_name: str,
    primitives: Optional[Dict[str, object]] = None,
    title: str = "NASTr ChimeraX Studio Scene",
    color_mode: str = "Base Identity",
) -> str:
    """Exports a portable declarative MolViewSpec (.mvsj) JSON scene for Mol* 5.12.0+."""
    prims = primitives or {"axis_segs": [], "kink_markers": []}
    children: List[Dict[str, object]] = []
    if len(pdb_id_or_name) == 4 and pdb_id_or_name.isalnum():
        src_url = f"https://files.rcsb.org/download/{pdb_id_or_name.upper()}.cif"
        children.append({
            "kind": "download",
            "params": {"url": src_url},
            "children": [{
                "kind": "parse",
                "params": {"format": "mmcif"},
                "children": [{
                    "kind": "structure",
                    "params": {"type": "model"},
                    "children": [{
                        "kind": "component",
                        "params": {"selector": "all"},
                        "children": [{
                            "kind": "representation",
                            "params": {"type": "cartoon"},
                            "children": [{
                                "kind": "color",
                                "params": {"color": "#2563EB" if color_mode != "Elastic Strain (kBT)" else "#F59E0B"},
                            }],
                        }],
                    }],
                }],
            }],
        })

    # Attach validated helical axis primitives
    if prims.get("axis_segs"):
        prim_children = []
        for seg in prims["axis_segs"]:
            prim_children.append({
                "kind": "primitive",
                "params": {
                    "kind": "tube",
                    "start": seg["p1"],
                    "end": seg["p2"],
                    "radius": seg["radius"],
                    "color": seg["color"],
                },
            })
        children.append({
            "kind": "primitives",
            "params": {"opacity": 0.92},
            "children": prim_children,
        })

    mvs = {
        "kind": "single",
        "metadata": {
            "title": title,
            "description": f"Generated by NASTr ChimeraX Studio ({color_mode})",
            "version": "1.0",
        },
        "root": {
            "kind": "root",
            "children": children,
        },
    }
    return json.dumps(mvs, indent=2)


def build_molstar_viewer_html(coord_text: str, fmt: str = "pdb", height_px: int = 580) -> str:
    """Lazy-loaded MIT-licensed Mol* 5.12.0 viewer iframe for RCSB/PDBe-grade rendering."""
    payload = json.dumps({"coord": coord_text, "fmt": "mmcif" if fmt.lower() in ("cif", "mmcif") else "pdb"})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/molstar@5.12.0/build/viewer/molstar.css" />
<style>
  html, body, #app {{ margin: 0; padding: 0; width: 100%; height: {height_px}px; overflow: hidden; background: #ffffff; }}
</style>
<script src="https://cdn.jsdelivr.net/npm/molstar@5.12.0/build/viewer/molstar.js"></script>
</head>
<body>
<div id="app"></div>
<script>
const DATA = {payload};
window.addEventListener('DOMContentLoaded', async () => {{
  if (typeof molstar === 'undefined') {{
    document.getElementById('app').innerHTML = '<div style="padding:24px;font-family:sans-serif;">Mol* 5.12.0 CDN unavailable offline. Use the exported .mvsj JSON locally or the offline Plotly 3D viewer.</div>';
    return;
  }}
  const viewer = await molstar.Viewer.create('app', {{
    layoutIsExpanded: false,
    layoutShowControls: false,
    layoutShowSequence: true,
    layoutShowLog: false,
    viewportShowExpand: true,
    viewportShowAnimation: true,
  }});
  await viewer.loadStructureFromData(DATA.coord, DATA.fmt, {{ dataLabel: 'NASTr Structure' }});
}});
</script>
</body>
</html>
"""
