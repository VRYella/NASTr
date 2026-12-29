"""Epistemic geometry, non-B motif detection, elastic strain, supercoiling,
triple-mode origin reorientation, and Convention Disagreement Index (CDI).

Built to complement NASTr's existing 3DNA / Curves+ / NUPARM engines without
duplicating core SO(3) algebra (reuses `nustruct_core.frames`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import gzip
import math
import numpy as np
import pandas as pd

from .frames import rotation_exp, rotation_log
from .templates import (
    PURINE_RING_ATOMS,
    PYRIMIDINE_RING_ATOMS,
    canonicalize_residue,
    load_standard_templates,
)

KB_KCAL_MOL_K = 0.00198720425864083
AlignMode = Literal["none", "global_helix", "central_bp"]
STEP_ORDER = ("Shift", "Slide", "Rise", "Tilt", "Roll", "Twist")


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.full_like(v, np.nan, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Fast Unified PDB / mmCIF Atom Reader (preserves B-factor, altloc, HETATM)
# ---------------------------------------------------------------------------

def _open_coord_text(path: str | Path) -> str:
    p = Path(path)
    if p.suffix.lower() == ".gz":
        return gzip.decompress(p.read_bytes()).decode("utf-8", errors="replace")
    return p.read_text(encoding="utf-8", errors="replace")


def parse_nucleic_residues(
    path: str | Path,
    model: int = 1,
    include_hetatm: bool = True,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Parses PDB or mmCIF into residue dicts with B-factors, occupancies, and
    deterministic altloc selection (highest occupancy, tie-break lowest B).
    Also returns whole-structure metadata (protein/ion/water counts).
    """
    p = Path(path)
    text = _open_coord_text(p)
    is_cif = p.suffix.lower() in {".cif", ".mmcif"} or (p.suffix.lower() == ".gz" and ".cif" in p.name.lower())
    raw_atoms: List[Tuple[str, str, str, str, str, str, np.ndarray, float, float, str]] = []
    meta = {"n_protein_atoms": 0, "n_ion_atoms": 0, "n_water_atoms": 0, "n_na_atoms": 0, "n_models": 1}
    ion_names = {"MG", "MN", "ZN", "CA", "NA", "K", "CL", "CO", "NI", "CU", "FE", "SR", "BA", "TL", "RB", "CS"}
    aa_names = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE",
    }

    if not is_cif:
        curr_model = 1
        seen_models = set()
        for line in text.splitlines():
            rec = line[:6].strip()
            if rec == "MODEL":
                try:
                    curr_model = int(line[6:].strip() or 1)
                    seen_models.add(curr_model)
                except ValueError:
                    pass
                continue
            if rec == "ENDMDL":
                continue
            if curr_model != model and seen_models:
                continue
            if rec not in ("ATOM", "HETATM"):
                continue
            if rec == "HETATM" and not include_hetatm:
                continue
            if len(line) < 54:
                continue
            aname = line[12:16].strip().upper().replace("*", "'")
            alt = line[16].strip()
            resname = line[17:20].strip().upper()
            chain = line[21].strip() or "_"
            resseq = line[22:26].strip()
            icode = line[26].strip()
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            try:
                occ = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
            except ValueError:
                occ = 1.0
            try:
                bf = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else float("nan")
            except ValueError:
                bf = float("nan")
            if resname in ("HOH", "WAT", "DOD"):
                meta["n_water_atoms"] += 1
                continue
            if resname in aa_names:
                meta["n_protein_atoms"] += 1
                continue
            if resname in ion_names:
                meta["n_ion_atoms"] += 1
                continue
            raw_atoms.append((rec, chain, resseq, icode, resname, aname, xyz, occ, bf, alt))
        meta["n_models"] = max(1, len(seen_models))
    else:
        # Lightweight mmCIF _atom_site loop parser (handles multi-char chain IDs!)
        import shlex
        lines = text.splitlines()
        i = 0
        cols: List[str] = []
        seen_models = set()
        while i < len(lines):
            ln = lines[i].strip()
            if ln == "loop_":
                j = i + 1
                cand_cols = []
                while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                    cand_cols.append(lines[j].strip().split(".", 1)[1])
                    j += 1
                if cand_cols:
                    cols = cand_cols
                    cidx = {c: k for k, c in enumerate(cols)}
                    i = j
                    while i < len(lines):
                        row_ln = lines[i].strip()
                        if not row_ln or row_ln.startswith(("#", "loop_", "_")):
                            break
                        try:
                            toks = shlex.split(row_ln)
                        except ValueError:
                            toks = row_ln.split()
                        if len(toks) < len(cols):
                            i += 1
                            continue
                        rec = toks[cidx["group_PDB"]] if "group_PDB" in cidx else "ATOM"
                        if rec == "HETATM" and not include_hetatm:
                            i += 1
                            continue
                        m_tok = toks[cidx["pdbx_PDB_model_num"]] if "pdbx_PDB_model_num" in cidx else "1"
                        try:
                            m_num = int(m_tok)
                        except ValueError:
                            m_num = 1
                        seen_models.add(m_num)
                        if m_num != model:
                            i += 1
                            continue
                        resname = (toks[cidx["label_comp_id"]] if "label_comp_id" in cidx else "").upper()
                        aname = (toks[cidx["label_atom_id"]] if "label_atom_id" in cidx else "").upper().replace("*", "'")
                        alt = toks[cidx["label_alt_id"]] if "label_alt_id" in cidx else ""
                        if alt in (".", "?"):
                            alt = ""
                        chain = toks[cidx.get("auth_asym_id", cidx.get("label_asym_id", 0))]
                        resseq = toks[cidx.get("auth_seq_id", cidx.get("label_seq_id", 0))]
                        icode = toks[cidx["pdbx_PDB_ins_code"]] if "pdbx_PDB_ins_code" in cidx else ""
                        if icode in (".", "?"):
                            icode = ""
                        try:
                            xyz = np.array([
                                float(toks[cidx["Cartn_x"]]),
                                float(toks[cidx["Cartn_y"]]),
                                float(toks[cidx["Cartn_z"]]),
                            ], dtype=np.float64)
                        except (KeyError, ValueError):
                            i += 1
                            continue
                        try:
                            occ = float(toks[cidx["occupancy"]]) if "occupancy" in cidx else 1.0
                        except ValueError:
                            occ = 1.0
                        try:
                            bf = float(toks[cidx["B_iso_or_equiv"]]) if "B_iso_or_equiv" in cidx else float("nan")
                        except ValueError:
                            bf = float("nan")
                        if resname in ("HOH", "WAT", "DOD"):
                            meta["n_water_atoms"] += 1
                        elif resname in aa_names:
                            meta["n_protein_atoms"] += 1
                        elif resname in ion_names:
                            meta["n_ion_atoms"] += 1
                        else:
                            raw_atoms.append((rec, chain, resseq, icode, resname, aname, xyz, occ, bf, alt))
                        i += 1
                    continue
            i += 1
        meta["n_models"] = max(1, len(seen_models))

    # Group into residues with deterministic altloc selection
    res_map: Dict[Tuple[str, str, str, str], Dict[str, object]] = {}
    res_order: List[Tuple[str, str, str, str]] = []
    for rec, chain, resseq, icode, resname, aname, xyz, occ, bf, alt in raw_atoms:
        key = (chain, resseq, icode, resname)
        if key not in res_map:
            cbase, is_mod, is_pur = canonicalize_residue(resname)
            # Filter out non-nucleotide small ligands (require at least base/sugar atoms later)
            res_map[key] = {
                "res_id": f"{chain}:{resname}{resseq}{icode}",
                "chain": chain,
                "resseq": resseq,
                "icode": icode,
                "resname": resname,
                "canonical_base": cbase,
                "is_modified": is_mod,
                "is_purine": is_pur,
                "is_hetatm": rec == "HETATM",
                "atoms": {},
                "b_factors": {},
                "occupancies": {},
                "_alt_rank": {},
            }
            res_order.append(key)
        entry = res_map[key]
        prev_rank = entry["_alt_rank"].get(aname)  # type: ignore[index]
        rank = (occ, -(bf if np.isfinite(bf) else 9999.0), 1 if alt in ("", "A") else 0)
        if prev_rank is None or rank > prev_rank:
            entry["atoms"][aname] = xyz          # type: ignore[index]
            entry["b_factors"][aname] = bf       # type: ignore[index]
            entry["occupancies"][aname] = occ    # type: ignore[index]
            entry["_alt_rank"][aname] = rank     # type: ignore[index]

    residues: List[Dict[str, object]] = []
    for key in res_order:
        r = res_map[key]
        r.pop("_alt_rank", None)
        atoms = r["atoms"]  # type: ignore[assignment]
        # Keep genuine nucleotide residues (>=3 ring atoms or C1'/P sugar-phosphate)
        ring_hits = sum(1 for a in (PURINE_RING_ATOMS if r["is_purine"] else PYRIMIDINE_RING_ATOMS) if a in atoms)
        if ring_hits >= 3 and r["canonical_base"] in ("A", "C", "G", "T", "U"):
            meta["n_na_atoms"] += len(atoms)
            residues.append(r)
    return residues, meta


# ---------------------------------------------------------------------------
# 2. Epistemic B-Factor-Weighted Kabsch Frame Fitting
# ---------------------------------------------------------------------------

def fit_epistemic_base_frames(residues: Sequence[Dict[str, object]], min_sigma2: float = 0.01) -> pd.DataFrame:
    """Fits every nucleotide onto authoritative Olson (2001) templates using
    inverse-variance B-factor weighting, returning RMSD, origin uncertainty,
    modified-base flag, and mean B-factor.
    """
    tpls = load_standard_templates()
    rows = []
    for res in residues:
        cbase = str(res["canonical_base"])
        resname = str(res["resname"])
        tpl = tpls.get(resname) or tpls.get(cbase)
        if tpl is None:
            continue
        atoms: Dict[str, np.ndarray] = res["atoms"]  # type: ignore[assignment]
        bfs: Dict[str, float] = res["b_factors"]      # type: ignore[assignment]
        ring_keys = PURINE_RING_ATOMS if res["is_purine"] else PYRIMIDINE_RING_ATOMS
        matched = [k for k in ring_keys if k in tpl and k in atoms]
        if len(matched) < 3:
            matched = [k for k in tpl if k in atoms]
        if len(matched) < 3:
            continue
        P = np.stack([tpl[k] for k in matched], axis=0)
        Q = np.stack([atoms[k] for k in matched], axis=0)
        b_vals = np.array([bfs.get(k, np.nan) for k in matched], dtype=np.float64)
        if np.all(np.isfinite(b_vals)) and np.any(b_vals > 0):
            sigma2 = np.maximum(b_vals / (8.0 * np.pi * np.pi), min_sigma2)
            w = 1.0 / sigma2
            w /= np.sum(w)
            origin_std = float(np.sqrt(np.sum((w * w) * sigma2)))
            mean_b = float(np.mean(b_vals))
            weight_mode = "B-factor inv-var"
        else:
            w = np.full(len(matched), 1.0 / len(matched), dtype=np.float64)
            origin_std = float("nan")
            mean_b = float(np.nanmean(b_vals)) if np.any(np.isfinite(b_vals)) else float("nan")
            weight_mode = "uniform"

        p_bar, q_bar = w @ P, w @ Q
        Pc, Qc = P - p_bar, Q - q_bar
        U, _, Vt = np.linalg.svd((Pc * w[:, None]).T @ Qc)
        d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t = q_bar - R @ p_bar
        sq_err = np.sum((Q - (P @ R.T + t)) ** 2, axis=1)
        rmsd = float(np.sqrt(np.sum(w * sq_err)))
        if not np.isfinite(origin_std):
            origin_std = rmsd / math.sqrt(len(matched))

        rows.append({
            "res_id": res["res_id"],
            "chain": res["chain"],
            "resname": resname,
            "canonical": cbase,
            "is_modified": bool(res["is_modified"]),
            "n_atoms_fit": len(matched),
            "fit_rmsd_A": rmsd,
            "origin_std_est_A": origin_std,
            "mean_B_A2": mean_b,
            "weight_mode": weight_mode,
            "quality_flag": "CHECK_FIT" if rmsd > 0.28 else "OK",
            "ox": float(t[0]), "oy": float(t[1]), "oz": float(t[2]),
            "nx": float(R[0, 2]), "ny": float(R[1, 2]), "nz": float(R[2, 2]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Lie-Algebra Step Diagnostics & Singularity-Safe Local Helical Check
# ---------------------------------------------------------------------------

def audit_steps_singularity(ref_frames_df: pd.DataFrame, engine: str = "3DNA", min_reliable_twist_deg: float = 10.0, reg_lambda_rad: float = 0.08) -> pd.DataFrame:
    """Computes exact SO(3) Lie-algebra step parameters + Tikhonov-regularized
    local screw-axis conditioning directly from `HelixResult.frame_tables['reference_frames']`.
    """
    if ref_frames_df is None or ref_frames_df.empty:
        return pd.DataFrame()
    sub = ref_frames_df[ref_frames_df["engine"] == engine].sort_values("level").reset_index(drop=True)
    if len(sub) < 2:
        return pd.DataFrame()
    rows = []
    for i in range(len(sub) - 1):
        a, b = sub.iloc[i], sub.iloc[i + 1]
        t1 = np.array([a["origin_x_A"], a["origin_y_A"], a["origin_z_A"]], dtype=np.float64)
        t2 = np.array([b["origin_x_A"], b["origin_y_A"], b["origin_z_A"]], dtype=np.float64)
        R1 = np.array([[a["R11"], a["R12"], a["R13"]], [a["R21"], a["R22"], a["R23"]], [a["R31"], a["R32"], a["R33"]]], dtype=np.float64)
        R2 = np.array([[b["R11"], b["R12"], b["R13"]], [b["R21"], b["R22"], b["R23"]], [b["R31"], b["R32"], b["R33"]]], dtype=np.float64)

        omega = rotation_log(R1.T @ R2, degrees=False)
        R_mid = R1 @ rotation_exp(0.5 * omega, degrees=False)
        d_mid = R_mid.T @ (t2 - t1)
        ang = np.degrees(omega)
        theta = float(np.linalg.norm(omega))
        bend_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(R1[:, 2], R2[:, 2])), -1.0, 1.0))))
        axis_cond = float(1.0 / max(math.sin(0.5 * theta), 1e-6))
        reliable = theta >= math.radians(min_reliable_twist_deg)

        if theta > 1e-9:
            u = omega / theta
            sgn = 1.0 if u[2] >= 0.0 else -1.0
            u_s, th_s = sgn * u, sgn * theta
            h_twist = float(np.degrees(th_s))
            h_rise = float(d_mid @ u_s)
            handed = "right" if h_twist > 2.0 else ("left" if h_twist < -2.0 else "ambiguous")
            d_perp = d_mid - float(d_mid @ u) * u
            half_cot = math.sin(theta) / (2.0 * (1.0 - math.cos(theta)) + reg_lambda_rad ** 2)
            disp = -half_cot * np.cross(u, d_perp)
            x_disp, y_disp = (float(disp[0]), float(disp[1])) if reliable else (np.nan, np.nan)
            incl = float(np.degrees(math.atan2(u_s[1], u_s[2]))) if reliable else np.nan
            tip = float(np.degrees(math.atan2(-u_s[0], u_s[2]))) if reliable else np.nan
        else:
            h_twist, h_rise, handed = 0.0, float(d_mid[2]), "ambiguous"
            x_disp = y_disp = incl = tip = np.nan

        rows.append({
            "step": i + 1,
            "Shift_SE3": float(d_mid[0]), "Slide_SE3": float(d_mid[1]), "Rise_SE3": float(d_mid[2]),
            "Tilt_SE3": float(ang[0]), "Roll_SE3": float(ang[1]), "Twist_SE3": float(ang[2]),
            "h_Rise_SE3": h_rise, "h_Twist_SE3": h_twist,
            "X_disp_reg": x_disp, "Y_disp_reg": y_disp, "Incl_reg": incl, "Tip_reg": tip,
            "bend_angle_deg": bend_deg,
            "handedness": handed,
            "axis_cond": axis_cond,
            "axis_reliable": reliable,
            "is_splayed_apart": bool(np.linalg.norm(t2 - t1) > 6.5 or bend_deg > 75.0),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Backbone BI/BII, Singularity-Free Sugar Pucker & Form Classification
# ---------------------------------------------------------------------------

def enrich_backbone_states(backbone_dfs: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Adds wrapped (epsilon-zeta), BI/BII state, and Altona-Sundaralingam pucker label."""
    if not backbone_dfs:
        return pd.DataFrame()
    parts = []
    for s_idx, df in enumerate(backbone_dfs, start=1):
        if df is None or df.empty:
            continue
        d = df.copy()
        d.insert(0, "strand", f"Strand {s_idx}")
        if "Epsil" in d.columns and "Zeta" in d.columns:
            diff = ((pd.to_numeric(d["Epsil"], errors="coerce") - pd.to_numeric(d["Zeta"], errors="coerce") + 180.0) % 360.0) - 180.0
            d["Eps-Zeta"] = diff
            d["BI/BII"] = np.where(diff.isna(), "NA", np.where(diff <= 0.0, "BI", "BII"))
        if "Phase" in d.columns:
            ph = pd.to_numeric(d["Phase"], errors="coerce") % 360.0
            bins = [-1, 18, 54, 90, 126, 162, 198, 234, 270, 306, 342, 361]
            labels = ["C3'-endo", "C4'-exo", "O4'-endo", "C1'-exo", "C2'-endo",
                      "C3'-exo", "C4'-endo", "O4'-exo", "C1'-endo", "C2'-exo", "C3'-endo_w"]
            pk = pd.cut(ph, bins=bins, labels=labels).astype(str).replace({"C3'-endo_w": "C3'-endo", "nan": "NA"})
            d["Pucker"] = pk
        if "Chi" in d.columns:
            ch = pd.to_numeric(d["Chi"], errors="coerce")
            d["Glycosidic"] = np.where(
                ch.isna(), "NA",
                np.where((ch >= -10.0) & (ch <= 100.0), "syn",
                         np.where((ch <= -90.0) | (ch >= 165.0), "anti", "high-anti"))
            )
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def classify_helix_form_advanced(step_audit_df: pd.DataFrame, backbone_df: pd.DataFrame) -> Dict[str, object]:
    if step_audit_df is None or step_audit_df.empty:
        return {"form": "undetermined", "median_h_twist": np.nan, "median_slide": np.nan, "median_phase": np.nan, "pct_BII": np.nan}
    med_tw = float(np.nanmedian(step_audit_df["h_Twist_SE3"]))
    med_sl = float(np.nanmedian(step_audit_df["Slide_SE3"]))
    med_ph = float(np.nanmedian(pd.to_numeric(backbone_df["Phase"], errors="coerce"))) if (backbone_df is not None and "Phase" in backbone_df.columns and not backbone_df.empty) else np.nan
    pct_bii = float(100.0 * (backbone_df["BI/BII"] == "BII").sum() / max(1, (backbone_df["BI/BII"].isin(["BI", "BII"])).sum())) if (backbone_df is not None and "BI/BII" in backbone_df.columns) else np.nan
    if med_tw < -5.0:
        form = "Z-form (left-handed)"
    elif np.isfinite(med_ph) and med_ph < 72.0 and med_sl < -0.5:
        form = "A-form"
    elif np.isfinite(med_ph) and 110.0 <= med_ph <= 210.0 and 28.0 <= med_tw <= 44.0:
        form = "B-form"
    elif 28.0 <= med_tw <= 44.0 and med_sl > -0.8:
        form = "B-like"
    else:
        form = "mixed / deformed"
    return {
        "form": form,
        "median_h_twist": med_tw,
        "median_slide": med_sl,
        "median_phase": med_ph,
        "pct_BII": pct_bii,
    }


# ---------------------------------------------------------------------------
# 5. Elastic Strain Energy (dU in kBT), Tetranucleotides & cgNA+ Assembly
# ---------------------------------------------------------------------------

def compute_elastic_strain_profile(
    steps_df: pd.DataFrame,
    engine: str = "3DNA",
    temperature_K: float = 298.15,
    mahalanobis_cutoff: float = 4.5,
    custom_ref_mean: Optional[np.ndarray] = None,
    custom_ref_K: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Mode-decomposed elastic frustration energy per step relative to either a
    user-supplied reference `(mu, K)` (e.g., Olson / ABC / cgNA+) or the robust
    empirical duplex baseline (clearly labeled `empirical_duplex_baseline`).
    """
    cols = [f"{p}|{engine}" for p in STEP_ORDER]
    if steps_df is None or steps_df.empty or not all(c in steps_df.columns for c in cols):
        return pd.DataFrame(), {}
    X = steps_df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    valid = np.all(np.isfinite(X), axis=1)
    if valid.sum() < 4:
        return pd.DataFrame(), {}
    kbt = KB_KCAL_MOL_K * temperature_K

    if custom_ref_mean is not None and custom_ref_K is not None:
        mu = np.asarray(custom_ref_mean, dtype=np.float64)
        K_kbt = np.asarray(custom_ref_K, dtype=np.float64)
        ref_source = "user_supplied_stiffness"
    else:
        Xv = X[valid]
        mu = np.median(Xv, axis=0)
        # Robust diagonal-shrunk covariance (handles short crystal duplexes cleanly!)
        diff = Xv - mu
        mad = np.median(np.abs(diff), axis=0)
        rob_std = np.maximum(1.4826 * mad, np.array([0.25, 0.25, 0.15, 2.0, 3.0, 3.0]))
        if Xv.shape[0] >= 10:
            cov_emp = np.cov(Xv, rowvar=False, ddof=1)
            cov_diag = np.diag(rob_std ** 2)
            cov = 0.5 * cov_emp + 0.5 * cov_diag  # Ledoit-Wolf-style shrinkage
        else:
            cov = np.diag(rob_std ** 2)
        K_kbt = np.linalg.inv(cov + 1e-6 * np.eye(6))  # directly in 1/unit^2 -> gives energy in kBT
        ref_source = "empirical_duplex_baseline (shrunk)"

    # Build tetranucleotide context labels X[YZ]W from `name` column (e.g. "CG/CG")
    names = steps_df["name"].astype(str).tolist() if "name" in steps_df.columns else [""] * len(steps_df)
    seq1 = "".join(n.split("/")[0][0] for n in names if "/" in n and n.split("/")[0]) + (names[-1].split("/")[0][-1] if names and "/" in names[-1] and len(names[-1].split("/")[0]) >= 2 else "")

    rows = []
    for i in range(len(X)):
        tetramer = seq1[i - 1:i + 3] if (1 <= i and i + 3 <= len(seq1)) else "XXXX"
        if not valid[i]:
            rows.append({"step": i + 1, "name": names[i], "tetramer": tetramer, "delta_U_kBT": np.nan, "regime": "invalid"})
            continue
        dq = X[i] - mu
        u_tot = 0.5 * float(dq @ K_kbt @ dq)
        d_m = math.sqrt(max(2.0 * u_tot, 0.0))
        u_ss = 0.5 * float(dq[:2] @ K_kbt[:2, :2] @ dq[:2])
        u_ax = 0.5 * float(dq[2] * K_kbt[2, 2] * dq[2])
        u_bd = 0.5 * float(dq[3:5] @ K_kbt[3:5, 3:5] @ dq[3:5])
        u_tw = 0.5 * float(dq[5] * K_kbt[5, 5] * dq[5])
        rows.append({
            "step": int(steps_df.iloc[i]["step"]) if "step" in steps_df.columns else i + 1,
            "name": names[i],
            "tetramer": tetramer,
            "Rise_A": float(X[i, 2]),
            "delta_U_kBT": u_tot,
            "u_axial_rise_kBT": u_ax,
            "u_bend_roll_tilt_kBT": u_bd,
            "u_twist_kBT": u_tw,
            "u_shift_slide_kBT": u_ss,
            "mahalanobis_d": d_m,
            "regime": "non_harmonic" if d_m > mahalanobis_cutoff else "harmonic",
        })
    df_out = pd.DataFrame(rows)
    meta = {
        "ref_source": ref_source,
        "temperature_K": temperature_K,
        "kBT_kcal_mol": kbt,
        "ref_mean": dict(zip(STEP_ORDER, [float(v) for v in mu])),
        "diag_force_k_kcal": dict(zip(STEP_ORDER, [float(kbt * K_kbt[j, j]) for j in range(6)])),
        "stiffness_matrix_kBT": K_kbt,
        "mean_delta_U_kBT": float(np.nanmean(df_out["delta_U_kBT"])),
        "max_delta_U_kBT": float(np.nanmax(df_out["delta_U_kBT"])),
        "n_non_harmonic": int((df_out["regime"] == "non_harmonic").sum()),
    }
    return df_out, meta


def summarize_tetranucleotides(strain_df: pd.DataFrame, steps_df: pd.DataFrame, engine: str = "3DNA", temperature_K: float = 298.15) -> pd.DataFrame:
    """Stratifies axial Rise, sigma_rise, marginal k_rise, Twist, and Roll by X[YZ]W."""
    if strain_df is None or strain_df.empty or steps_df is None or steps_df.empty:
        return pd.DataFrame()
    kbt = KB_KCAL_MOL_K * temperature_K
    df = strain_df[["step", "tetramer", "delta_U_kBT"]].copy()
    for p in ("Rise", "Roll", "Twist", "Slide"):
        col = f"{p}|{engine}"
        if col in steps_df.columns:
            df[p] = pd.to_numeric(steps_df[col], errors="coerce").values
    df = df[df["tetramer"].str.len() == 4]
    df = df[~df["tetramer"].str.contains("X")]
    if df.empty:
        return pd.DataFrame()
    rows = []
    for kmer, g in df.groupby("tetramer"):
        r = g["Rise"].dropna()
        sig = float(r.std(ddof=1)) if len(r) >= 2 else np.nan
        kr = float(kbt / max(sig ** 2, 1e-12)) if np.isfinite(sig) else np.nan
        rows.append({
            "tetranucleotide": kmer,
            "dinucleotide": kmer[1:3],
            "n": len(g),
            "mean_rise_A": float(r.mean()) if len(r) else np.nan,
            "sigma_rise_A": sig,
            "marginal_k_rise_kcal": kr,
            "mean_roll_deg": float(g["Roll"].mean()) if "Roll" in g else np.nan,
            "mean_twist_deg": float(g["Twist"].mean()) if "Twist" in g else np.nan,
            "mean_strain_kBT": float(g["delta_U_kBT"].mean()),
        })
    return pd.DataFrame(rows).sort_values("mean_strain_kBT", ascending=False).reset_index(drop=True)


def assemble_cgnaplus_banded_stiffness(dimer_blocks_42x42: Sequence[np.ndarray]) -> np.ndarray:
    """Assembles overlapping 42x42 cgNA+ dimer blocks with 18x18 diagonal overlap."""
    m = len(dimer_blocks_42x42)
    if m == 0:
        raise ValueError("Provide at least one 42x42 dimer block.")
    stride = 24
    dim = stride * (m - 1) + 42
    K_global = np.zeros((dim, dim), dtype=np.float64)
    for i, blk in enumerate(dimer_blocks_42x42):
        b = np.asarray(blk, dtype=np.float64)
        if b.shape != (42, 42):
            raise ValueError(f"Expected 42x42 block at index {i}, got {b.shape}.")
        s = i * stride
        K_global[s:s + 42, s:s + 42] += b
    return K_global


# ---------------------------------------------------------------------------
# 6. Non-B Motifs: Kinks, G/I-Quadruplexes, i-Motifs & Analytical Gauss Writhe
# ---------------------------------------------------------------------------

def detect_kinks(step_audit_df: pd.DataFrame, angle_cutoff_deg: float = 22.0, z_thresh: float = 3.0) -> Dict[str, object]:
    if step_audit_df is None or step_audit_df.empty:
        return {"kink_steps": [], "median_bend_deg": np.nan, "max_bend_deg": np.nan}
    bends = step_audit_df["bend_angle_deg"].to_numpy(dtype=np.float64)
    fin = bends[np.isfinite(bends)]
    if fin.size == 0:
        return {"kink_steps": [], "median_bend_deg": np.nan, "max_bend_deg": np.nan}
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med)))
    sig = max(1.4826 * mad, 1.0)
    kinks = [
        int(step_audit_df.iloc[i]["step"])
        for i, b in enumerate(bends)
        if np.isfinite(b) and (b >= angle_cutoff_deg or (b - med) / sig >= z_thresh)
    ]
    return {
        "kink_steps": kinks,
        "median_bend_deg": med,
        "robust_sigma_deg": sig,
        "max_bend_deg": float(np.max(fin)),
    }


def detect_nonb_motifs_from_residues(residues: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Detects G/I-quadruplex quartets (including polyI fibers & 1KF1!) and
    hemiprotonated C:C+ i-motif base pairs directly from atomic coordinates.
    """
    purines = [r for r in residues if r["canonical_base"] == "G"]  # G, DG, I, DI, 8OG etc.
    cytosines = [r for r in residues if r["canonical_base"] == "C"]

    # G/I quartet detection via O6...N1/N2/C8/N7 neighbor graph + 4-cycle coplanarity
    def _centroid(r):
        a = r["atoms"]
        pts = [a[k] for k in ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4") if k in a]
        return np.mean(pts, axis=0) if pts else None

    def _normal(r):
        a = r["atoms"]
        pts = [a[k] for k in ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4") if k in a]
        if len(pts) < 4:
            return None
        P = np.stack(pts, axis=0)
        _, _, Vt = np.linalg.svd(P - P.mean(axis=0))
        return Vt[2]

    p_cents = [_centroid(r) for r in purines]
    p_norms = [_normal(r) for r in purines]
    adj: Dict[int, set] = {i: set() for i in range(len(purines))}
    for i in range(len(purines)):
        ai = purines[i]["atoms"]
        if "O6" not in ai or p_norms[i] is None:
            continue
        for j in range(len(purines)):
            if i == j or p_norms[j] is None:
                continue
            aj = purines[j]["atoms"]
            if "N1" not in aj:
                continue
            # Coplanar check (normal dot > 0.72 ~ <44 deg)
            if abs(float(np.dot(p_norms[i], p_norms[j]))) < 0.72:
                continue
            # Hoogsteen quartet bond proxies: O6(i)...N1(j) and (N7(j) to N2/O6 or centroid spacing)
            d_o6_n1 = float(np.linalg.norm(ai["O6"] - aj["N1"]))
            d_n7_n2 = float(np.linalg.norm(ai["N7"] - aj["N2"])) if ("N7" in ai and "N2" in aj) else float("nan")
            d_c1 = float(np.linalg.norm(p_cents[i] - p_cents[j])) if (p_cents[i] is not None and p_cents[j] is not None) else 99.0
            if (2.3 <= d_o6_n1 <= 3.7 and 4.0 <= d_c1 <= 7.2) and (not np.isfinite(d_n7_n2) or d_n7_n2 <= 4.3):
                adj[i].add(j)
                adj[j].add(i)

    quartets = []
    seen_q = set()
    for a in range(len(purines)):
        for b in adj[a]:
            if b <= a:
                continue
            for c in adj[b]:
                if c in (a, b) or c <= a:
                    continue
                for d in adj[c]:
                    if d in (a, b, c) or d <= a or a not in adj[d]:
                        continue
                    key = tuple(sorted((a, b, c, d)))
                    if key in seen_q:
                        continue
                    pts = np.stack([p_cents[k] for k in key], axis=0)
                    cen = pts.mean(axis=0)
                    _, _, Vt = np.linalg.svd(pts - cen)
                    plan_rmsd = float(np.sqrt(np.mean(((pts - cen) @ Vt[2]) ** 2)))
                    if plan_rmsd <= 0.85:
                        seen_q.add(key)
                        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
                        diag_span = float(np.mean(np.sort(dists[np.triu_indices(4, k=1)])[-2:]))
                        quartets.append({
                            "members": [purines[k]["res_id"] for k in key],
                            "base_type": purines[key[0]]["resname"],
                            "center": cen,
                            "normal": Vt[2],
                            "planarity_rmsd_A": plan_rmsd,
                            "diagonal_span_A": diag_span,
                        })

    # Order stacked quartets along mean normal to compute inter-tetrad rise
    quartet_rows = []
    if quartets:
        n_ref = quartets[0]["normal"]
        quartets.sort(key=lambda q: float(np.dot(q["center"], n_ref)))
        for idx, q in enumerate(quartets):
            rise = float(abs(np.dot(q["center"] - quartets[idx - 1]["center"], n_ref))) if idx > 0 else np.nan
            quartet_rows.append({
                "quartet": idx + 1,
                "members": ", ".join(q["members"]),
                "planarity_rmsd_A": round(q["planarity_rmsd_A"], 3),
                "diagonal_span_A": round(q["diagonal_span_A"], 2),
                "inter_tetrad_rise_A": round(rise, 2) if np.isfinite(rise) else np.nan,
                "cx": float(q["center"][0]), "cy": float(q["center"][1]), "cz": float(q["center"][2]),
            })

    # C:C+ i-motif pairs (short N3...N3)
    cc_pairs = []
    for i in range(len(cytosines)):
        ai = cytosines[i]["atoms"]
        if "N3" not in ai:
            continue
        for j in range(i + 1, len(cytosines)):
            aj = cytosines[j]["atoms"]
            if "N3" not in aj:
                continue
            d_n3 = float(np.linalg.norm(ai["N3"] - aj["N3"]))
            if 2.4 <= d_n3 <= 3.15:
                cc_pairs.append({
                    "base1": cytosines[i]["res_id"],
                    "base2": cytosines[j]["res_id"],
                    "N3_N3_dist_A": round(d_n3, 3),
                })

    return {
        "n_quartets": len(quartet_rows),
        "quartets": pd.DataFrame(quartet_rows),
        "n_imotif_cc_plus": len(cc_pairs),
        "imotif_pairs": pd.DataFrame(cc_pairs),
        "raw_quartets": quartets,
    }


def compute_supercoiling_writhe(bp_origins: np.ndarray, step_twists_deg: np.ndarray, closed: bool = False) -> Dict[str, float]:
    """Exact polygonal Gauss writhe (Klenin & Langowski 2000, Method 1a), Tw, and Lk."""
    pts = np.asarray(bp_origins, dtype=np.float64)
    tw_turns = float(np.nansum(step_twists_deg) / 360.0)
    n = pts.shape[0]
    if n < 4:
        return {"Tw": tw_turns, "Wr": 0.0, "Lk": tw_turns}
    m = n if closed else n - 1
    wr_sum = 0.0
    for i in range(m):
        i2 = (i + 1) % n
        r1, r2 = pts[i], pts[i2]
        r12 = r2 - r1
        for j in range(i + 1, m):
            if j == i + 1 or (closed and i == 0 and j == m - 1):
                continue
            j2 = (j + 1) % n
            r3, r4 = pts[j], pts[j2]
            r34 = r4 - r3
            r13, r14, r23, r24 = r3 - r1, r4 - r1, r3 - r2, r4 - r2
            c1, c2 = np.cross(r13, r14), np.cross(r14, r24)
            c3, c4 = np.cross(r24, r23), np.cross(r23, r13)
            l1, l2, l3, l4 = (float(np.linalg.norm(c)) for c in (c1, c2, c3, c4))
            if min(l1, l2, l3, l4) < 1e-12:
                continue
            n1, n2, n3, n4 = c1 / l1, c2 / l2, c3 / l3, c4 / l4
            omega_star = (
                math.asin(max(-1.0, min(1.0, float(np.dot(n1, n2)))))
                + math.asin(max(-1.0, min(1.0, float(np.dot(n2, n3)))))
                + math.asin(max(-1.0, min(1.0, float(np.dot(n3, n4)))))
                + math.asin(max(-1.0, min(1.0, float(np.dot(n4, n1)))))
            )
            vol = float(np.dot(np.cross(r34, r12), r13))
            if vol > 1e-12:
                wr_sum += omega_star
            elif vol < -1e-12:
                wr_sum -= omega_star
    wr = wr_sum / (2.0 * math.pi)
    return {"Tw": tw_turns, "Wr": wr, "Lk": tw_turns + wr}


# ---------------------------------------------------------------------------
# 7. Triple-Mode Crystal Origin Reorientation & Lossless PDB Exporter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OriginTransform:
    origin: np.ndarray
    rotation: np.ndarray
    mode: AlignMode
    explained_axis_ratio: float
    det_R: float
    ortho_err: float
    n_pairs_used: int

    def apply(self, coords: np.ndarray) -> np.ndarray:
        return (np.asarray(coords, dtype=np.float64) - self.origin) @ self.rotation

    def inverse(self, canonical_coords: np.ndarray) -> np.ndarray:
        return np.asarray(canonical_coords, dtype=np.float64) @ self.rotation.T + self.origin


def compute_origin_reorientation(ref_frames_df: pd.DataFrame, mode: AlignMode = "global_helix", engine: str = "3DNA", trim_ends: bool = True, bp_index: Optional[int] = None) -> OriginTransform:
    """Computes right-handed transform moving a duplex (and partners) to `(0, 0, 0)`."""
    if mode == "none" or ref_frames_df is None or ref_frames_df.empty:
        return OriginTransform(np.zeros(3), np.eye(3), "none", 1.0, 1.0, 0.0, 0)
    sub = ref_frames_df[ref_frames_df["engine"] == engine].sort_values("level").reset_index(drop=True)
    if sub.empty:
        sub = ref_frames_df.sort_values("level").reset_index(drop=True)
    origins = sub[["origin_x_A", "origin_y_A", "origin_z_A"]].to_numpy(dtype=np.float64)
    n = len(origins)
    mid = (n // 2) if bp_index is None else max(0, min(n - 1, int(bp_index)))
    row_m = sub.iloc[mid]
    R_mid = np.array([[row_m["R11"], row_m["R12"], row_m["R13"]],
                      [row_m["R21"], row_m["R22"], row_m["R23"]],
                      [row_m["R31"], row_m["R32"], row_m["R33"]]], dtype=np.float64)

    if mode == "central_bp" or n == 1:
        U, _, Vt = np.linalg.svd(R_mid)
        R = U @ Vt
        if np.linalg.det(R) < 0.0:
            U[:, 2] *= -1.0
            R = U @ Vt
        return OriginTransform(origins[mid].copy(), R, "central_bp", 1.0, float(np.linalg.det(R)), float(np.max(np.abs(R.T @ R - np.eye(3)))), 1)

    idx = np.arange(1, n - 1) if (trim_ends and n >= 4) else np.arange(n)
    pts = origins[idx]
    o_global = pts.mean(axis=0)
    _, svals, Vt = np.linalg.svd(pts - o_global, full_matrices=False)
    denom = float(np.sum(svals ** 2))
    explained = float((svals[0] ** 2) / denom) if denom > 1e-12 else 0.0

    e_z = _unit(Vt[0])
    if float(np.dot(origins[-1] - origins[0], e_z)) < 0.0:
        e_z = -e_z
    x_ref = R_mid[:, 0]
    x_proj = x_ref - float(np.dot(x_ref, e_z)) * e_z
    if float(np.linalg.norm(x_proj)) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(e_z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_proj = fallback - float(np.dot(fallback, e_z)) * e_z
    e_x = _unit(x_proj)
    e_y = _unit(np.cross(e_z, e_x))
    R = np.column_stack((e_x, e_y, e_z))
    return OriginTransform(o_global, R, "global_helix", explained, float(np.linalg.det(R)), float(np.max(np.abs(R.T @ R - np.eye(3)))), int(idx.size))


def transform_pdb_text(pdb_text: str, tf: OriginTransform) -> str:
    """Applies `tf` identically to EVERY ATOM/HETATM line (DNA, protein, ions, waters)."""
    out_lines = [f"REMARK 900 NASTr ChimeraX Studio reoriented mode={tf.mode} explained_axis_ratio={tf.explained_axis_ratio:.4f}"]
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                x2, y2, z2 = tf.apply(xyz)
                out_lines.append(f"{line[:30]}{x2:8.3f}{y2:8.3f}{z2:8.3f}{line[54:]}")
                continue
            except ValueError:
                pass
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


# ---------------------------------------------------------------------------
# 8. Convention Disagreement Index (CDI)
# ---------------------------------------------------------------------------

def compute_cdi_report(steps_df: pd.DataFrame) -> pd.DataFrame:
    """Decomposes disagreement across 3DNA, Curves+, and NUPARM step parameters."""
    if steps_df is None or steps_df.empty:
        return pd.DataFrame()
    pairs = [
        ("3DNA", "Curves+", "Axis definition (step mid-frame vs global curvilinear)"),
        ("3DNA", "NUPARM", "Frame convention (Tsukuba vs NUPARM local frame)"),
        ("Curves+", "NUPARM", "Combined axis + frame convention"),
    ]
    rows = []
    for e1, e2, cause in pairs:
        for p in STEP_ORDER:
            c1, c2 = f"{p}|{e1}", f"{p}|{e2}"
            if c1 not in steps_df.columns or c2 not in steps_df.columns:
                continue
            a = pd.to_numeric(steps_df[c1], errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(steps_df[c2], errors="coerce").to_numpy(dtype=np.float64)
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() == 0:
                continue
            diff = b[m] - a[m]
            r_val = float(np.corrcoef(a[m], b[m])[0, 1]) if (m.sum() >= 3 and np.std(a[m]) > 1e-9 and np.std(b[m]) > 1e-9) else np.nan
            rows.append({
                "comparison": f"{e1} vs {e2}",
                "parameter": p,
                "unit": "Å" if p in ("Shift", "Slide", "Rise") else "°",
                "n_steps": int(m.sum()),
                "MAE": float(np.mean(np.abs(diff))),
                "bias": float(np.mean(diff)),
                "RMSE": float(np.sqrt(np.mean(diff ** 2))),
                "max_abs_diff": float(np.max(np.abs(diff))),
                "pearson_r": r_val,
                "dominant_cause": cause,
            })
    return pd.DataFrame(rows)
