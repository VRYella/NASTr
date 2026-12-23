"""Advanced DNA groove, curvature, ensemble-flexibility and stiffness analyses.

Important scientific boundaries:
* Groove values are taken from the implemented Curves+ and phosphate-reference
  tables when available; their definitions are retained and never conflated.
* Curvature from a solved structure is observed structural curvature, not a
  sequence-only intrinsic-curvature prediction.
* Dynamic flexibility and ensemble-derived stiffness require multiple aligned
  coordinate models. A single static structure cannot determine either.
* Stiffness is an effective harmonic estimate from ensemble covariance and is
  only physically interpretable for sufficiently sampled, equilibrated ensembles.
"""
from __future__ import annotations
from pathlib import Path
import math
import re
import numpy as np
import pandas as pd

STEP_PARAMS = ["Shift", "Slide", "Rise", "Tilt", "Roll", "Twist"]
KB_KCAL = 0.00198720425864083


def _finite(x):
    return np.asarray(x, dtype=float)


def _unit(v):
    v = _finite(v)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.full_like(v, np.nan)


def _curvature_from_points(points):
    """Discrete curvature (1/Å) from a sequence of ordered base-pair centres.

    For three successive points, curvature is 2*sin(turning_angle/2) divided
    by the mean adjacent chord length. Endpoints are undefined.
    """
    p = _finite(points)
    rows = []
    for i in range(1, len(p)-1):
        a, b = p[i]-p[i-1], p[i+1]-p[i]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if min(la, lb) < 1e-8:
            curv, angle = np.nan, np.nan
        else:
            u, v = a/la, b/lb
            angle = math.degrees(math.acos(float(np.clip(np.dot(u, v), -1, 1))))
            curv = 2.0*math.sin(math.radians(angle)/2.0) / ((la+lb)/2.0)
        rows.append({"base_pair_position": i+1, "turning_angle_deg": angle,
                     "curvature_A_inv": curv,
                     "radius_of_curvature_A": (1.0/curv if np.isfinite(curv) and curv > 1e-12 else np.nan)})
    return pd.DataFrame(rows)


def _helix_pair_centres(helix_result):
    out=[]
    for p in helix_result.helix.pairs:
        out.append((np.asarray(p.i.o, float)+np.asarray(p.j.o, float))/2.0)
    return np.asarray(out, float)


def groove_geometry(result):
    """Collect groove measurements with source-specific definitions preserved."""
    frames=[]
    for hi, hr in enumerate(result.get("helices", []), 1):
        df=getattr(hr, "grooves", None)
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        d=df.copy(); d.insert(0, "helix", hi)
        d["measurement_source"]="NASTr integrated engine output"
        # Curves+ W/D and phosphate-derived widths remain separate variables.
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def intrinsic_curvature(result):
    """Return observed structural curvature and local bend descriptors.

    The name is retained for the requested analysis category, but the returned
    values are explicitly labelled as observed geometry. Sequence-intrinsic
    curvature requires a validated sequence-dependent wedge/roll model.
    """
    frames=[]
    for hi, hr in enumerate(result.get("helices", []), 1):
        pts=_helix_pair_centres(hr)
        if len(pts)<3: continue
        d=_curvature_from_points(pts)
        if d.empty: continue
        d.insert(0,"helix",hi)
        # Pair-step bend magnitude from a named engine's tilt and roll.
        step=getattr(hr,"steps",pd.DataFrame())
        if isinstance(step,pd.DataFrame) and not step.empty:
            eng="3DNA" if "Tilt|3DNA" in step else next((x for x in ("Curves+","NUPARM") if f"Tilt|{x}" in step),None)
            if eng:
                tilt=pd.to_numeric(step[f"Tilt|{eng}"],errors="coerce").to_numpy(float)
                roll=pd.to_numeric(step[f"Roll|{eng}"],errors="coerce").to_numpy(float)
                n=min(len(tilt),len(roll),len(d))
                d.loc[:n-1,"step_bend_magnitude_deg"] = np.sqrt(tilt[:n]**2+roll[:n]**2)
                d.loc[:n-1,"step_parameter_source"] = eng
        d["interpretation"]="Observed curvature of the supplied structural model; not sequence-only intrinsic curvature"
        frames.append(d)
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()


def _model_numbers(path):
    """Detect coordinate models. PDB MODEL records supported; mmCIF model scan."""
    p=Path(path)
    opener=__import__("gzip").open if p.suffix.lower()==".gz" else open
    mode="rt"
    nums=set()
    with opener(p,mode,errors="replace") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                m=re.search(r"MODEL\s+(\d+)",line)
                if m: nums.add(int(m.group(1)))
    if nums: return sorted(nums)
    # Single-model PDB or CIF; avoid treating repeated atoms as separate models.
    if p.name.lower().endswith((".cif",".mmcif",".cif.gz",".mmcif.gz")):
        with opener(p,mode,errors="replace") as fh:
            in_atom=False; cols=[]; model_idx=None; vals=set()
            for line in fh:
                s=line.strip()
                if s=="loop_": in_atom=False; cols=[]; continue
                if s.startswith("_atom_site."):
                    cols.append(s.split()[0].split(".",1)[1]); in_atom=True
                    if cols[-1]=="pdbx_PDB_model_num": model_idx=len(cols)-1
                    continue
                if in_atom and s and not s.startswith(("#","_","data_","loop_")):
                    toks=s.split()
                    if model_idx is not None and len(toks)>model_idx:
                        try: vals.add(int(toks[model_idx]))
                        except ValueError: pass
                elif in_atom and s.startswith("#") and vals: break
            if vals: return sorted(vals)
    return [1]


def _kabsch(moving, reference):
    x=np.asarray(moving,float); y=np.asarray(reference,float)
    xc=x.mean(0); yc=y.mean(0)
    u,_,vt=np.linalg.svd((x-xc).T@(y-yc))
    fix=np.eye(3); fix[2,2]=np.linalg.det(u@vt)
    rot=u@fix@vt
    return rot, yc-xc@rot


def _model_residue_coordinates(path, model):
    from nustruct_core.structure import read_structure, nucleotides
    residues=nucleotides(read_structure(path,model=model))
    out={}
    for r in residues:
        if "C1'" in r.atoms:
            key=(r.chain,r.resseq,r.icode.strip(),r.resname)
            out[key]={"c1":np.asarray(r.atoms["C1'"],float),
                      "normal":_unit(r.R[:,2]) if r.R is not None else np.full(3,np.nan),
                      "base":r.base}
    return out


def ensemble_dynamics(path, model_numbers=None, temperature_K=300.0, min_models=3,
                      run_step_models=True):
    """Estimate structural fluctuations and harmonic effective stiffness.

    Coordinate RMSF is computed after Kabsch alignment on common C1' anchors.
    Step covariance is estimated from per-model 3DNA-style step parameters.
    K = kBT * C^{-1}; this is an effective harmonic approximation, not a
    force-field-derived material constant. At least three models are required
    for descriptive covariance; substantially more are recommended.
    """
    from nustruct_core.pipeline import analyze_pdb
    models=list(model_numbers or _model_numbers(path))
    status=[]
    if len(models)<min_models:
        return {"status":"unavailable", "reason":f"Only {len(models)} coordinate model(s); at least {min_models} are required for ensemble estimates.",
                "models":pd.DataFrame(),"rmsf":pd.DataFrame(),"stiffness":pd.DataFrame(),"stiffness_matrix":pd.DataFrame(),"covariance":pd.DataFrame(),"method":{}}
    maps={}
    for m in models:
        try: maps[m]=_model_residue_coordinates(path,m)
        except Exception as e: status.append(f"Model {m} could not be parsed: {e}")
    good=list(maps)
    if len(good)<min_models:
        return {"status":"unavailable","reason":"Too few coordinate models parsed successfully.","models":pd.DataFrame(),"rmsf":pd.DataFrame(),"stiffness":pd.DataFrame(),"stiffness_matrix":pd.DataFrame(),"covariance":pd.DataFrame(),"method":{"warnings":status}}
    common=set.intersection(*(set(maps[m]) for m in good))
    keys=sorted(common)
    if len(keys)<3:
        return {"status":"unavailable","reason":"Fewer than three common nucleotide C1′ anchors across models.","models":pd.DataFrame(),"rmsf":pd.DataFrame(),"stiffness":pd.DataFrame(),"stiffness_matrix":pd.DataFrame(),"covariance":pd.DataFrame(),"method":{"warnings":status}}
    ref=np.vstack([maps[good[0]][k]["c1"] for k in keys])
    aligned=[]; normal_aligned=[]
    for m in good:
        xyz=np.vstack([maps[m][k]["c1"] for k in keys])
        rot,trans=_kabsch(xyz,ref)
        aligned.append(xyz@rot+trans)
        normal_aligned.append(np.vstack([maps[m][k]["normal"]@rot for k in keys]))
    arr=np.stack(aligned,axis=0); mean=arr.mean(axis=0)
    rmsf=np.sqrt(np.mean(np.sum((arr-mean[None,:,:])**2,axis=2),axis=0))
    normals=np.stack(normal_aligned,axis=0)
    normal_mean=np.nanmean(normals,axis=0); normal_mean/=np.maximum(np.linalg.norm(normal_mean,axis=1)[:,None],1e-12)
    dots=np.clip(np.sum(normals*normal_mean[None,:,:],axis=2),-1,1)
    orient_sd=np.degrees(np.sqrt(np.nanmean(np.arccos(dots)**2,axis=0)))
    rmsf_df=pd.DataFrame([{"chain":k[0],"resseq":k[1],"icode":k[2],"resname":k[3],"base":maps[good[0]][k]["base"],"RMSF_A":float(rmsf[i]),"base_normal_angular_RMS_deg":float(orient_sd[i])} for i,k in enumerate(keys)])
    model_rows=[{"model":m,"common_nucleotide_anchors":len(keys)} for m in good]
    stiffness_df=pd.DataFrame(); stiffness_matrix_df=pd.DataFrame(); cov_df=pd.DataFrame(); step_samples=[]
    if run_step_models:
        for m in good:
            try:
                rr=analyze_pdb(path,model=m,min_bp=4,dna_only=True,curves_fit=False,multiplexes=False)
                if rr.get("helices"):
                    st=rr["helices"][0].steps
                    cols=[f"{p}|3DNA" for p in STEP_PARAMS]
                    if all(c in st.columns for c in cols):
                        x=st[cols].apply(pd.to_numeric,errors="coerce").to_numpy(float)
                        for i,row in enumerate(x):
                            if np.all(np.isfinite(row)): step_samples.append({"model":m,"step":i+1,**dict(zip(STEP_PARAMS,row))})
            except Exception as e: status.append(f"Step analysis failed for model {m}: {e}")
    if step_samples:
        sdf=pd.DataFrame(step_samples)
        # Estimate covariance across model/step observations only after matching step indices.
        wide=sdf.pivot_table(index="step",columns="model",values=STEP_PARAMS,aggfunc="mean")
        residuals=[]
        for step in wide.index:
            block=wide.loc[step]
            step_rows=[]
            for m in good:
                try: row=np.array([block[(p,m)] for p in STEP_PARAMS],float)
                except Exception: continue
                if np.all(np.isfinite(row)): step_rows.append(row)
            if len(step_rows)>=3:
                step_array=np.asarray(step_rows,float)
                residuals.extend(step_array-step_array.mean(axis=0,keepdims=True))
        if len(residuals)>=max(6,len(STEP_PARAMS)+1):
            X=np.asarray(residuals,float); C=np.cov(X,rowvar=False,ddof=1)
            # Numerical ridge regularization is reported; it does not create information.
            scale=max(float(np.trace(C)/len(STEP_PARAMS)),1e-8); ridge=scale*1e-6
            Creg=C+np.eye(len(STEP_PARAMS))*ridge
            K=KB_KCAL*float(temperature_K)*np.linalg.pinv(Creg)
            cov_df=pd.DataFrame(C,index=STEP_PARAMS,columns=STEP_PARAMS)
            stiffness_matrix_df=pd.DataFrame(K,index=STEP_PARAMS,columns=STEP_PARAMS)
            stiffness_df=pd.DataFrame([{"deformation_coordinate":p,"variance":float(C[i,i]),
                "effective_diagonal_stiffness_kcal_mol_unit2":float(K[i,i]),
                "unit":"mixed: Å for Shift/Slide/Rise; degree for Tilt/Roll/Twist"} for i,p in enumerate(STEP_PARAMS)])
            status.append("Effective stiffness uses within-step, across-model residual covariance before pooling steps. Steps and trajectory frames can remain correlated; the estimate is not an independent-sample force constant.")
        else: status.append("Insufficient complete step observations for a six-dimensional stiffness estimate.")
    return {"status":"available","reason":"Ensemble coordinate fluctuations calculated.","models":pd.DataFrame(model_rows),"rmsf":rmsf_df,
            "stiffness":stiffness_df,"stiffness_matrix":stiffness_matrix_df,"covariance":cov_df,"method":{"models_used":good,"common_nucleotide_anchors":len(keys),
            "alignment":"Per-model Kabsch alignment using common nucleotide C1′ coordinates.",
            "RMSF":"Root-mean-square positional fluctuation about the ensemble mean after rigid-body alignment.",
            "stiffness":"Harmonic effective estimate K = kBT C^{-1}; not a force-field stiffness and not valid without equilibrated, sufficiently sampled ensembles.",
            "temperature_K":float(temperature_K),"warnings":status}}


def advanced_dna_report(path, result, temperature_K=300.0, include_ensemble=True):
    grooves=groove_geometry(result)
    curvature=intrinsic_curvature(result)
    ensemble=ensemble_dynamics(path,temperature_K=temperature_K) if include_ensemble else {"status":"not_requested","reason":"Ensemble analysis was not requested."}
    intrinsic_curvatures=[]
    for hi, hr in enumerate(result.get("helices", []), 1):
        seq="".join(pair.i.base for pair in hr.helix.pairs)
        item=sequence_intrinsic_curvature(seq) if seq else {"status":"unavailable","reason":"No duplex sequence was recovered.","steps":pd.DataFrame(),"path":pd.DataFrame(),"summary":{}}
        item["helix"]=hi
        for table_name in ("steps","path","curvature"):
            if isinstance(item.get(table_name),pd.DataFrame) and not item[table_name].empty:
                item[table_name].insert(0,"helix",hi)
        intrinsic_curvatures.append(item)
    intrinsic=intrinsic_curvatures[0] if intrinsic_curvatures else {"status":"unavailable","reason":"No duplex sequence was recovered.","steps":pd.DataFrame(),"path":pd.DataFrame(),"summary":{}}
    return {"grooves":grooves,"curvature":curvature,"intrinsic_curvature":intrinsic,"intrinsic_curvatures":intrinsic_curvatures,"ensemble":ensemble,
            "coverage":pd.DataFrame([
                {"component":"Groove geometry","status":"calculated" if (not grooves.empty and grooves.select_dtypes(include=[np.number]).drop(columns=["helix","level"],errors="ignore").notna().any().any()) else "unavailable","basis":"Source-labelled Curves+/phosphate-reference groove tables; values may be missing at termini"},
                {"component":"Observed structural curvature","status":"calculated" if not curvature.empty else "unavailable","basis":"Discrete curvature of ordered base-pair midpoint trace"},
                {"component":"Sequence-intrinsic curvature prediction","status":"calculated" if intrinsic.get("status")=="available" else "unavailable","basis":"Empirical BMHT dinucleotide wedge model; model-specific prediction, not observed structural curvature"},
                {"component":"Dynamic flexibility","status":"calculated" if ensemble.get("status")=="available" else "unavailable","basis":"Multi-model coordinate ensemble; aligned RMSF and base-normal fluctuations"},
                {"component":"Mechanical stiffness","status":"calculated" if not ensemble.get("stiffness",pd.DataFrame()).empty else "unavailable","basis":"Ensemble covariance harmonic approximation; see method limitations"},
            ])}

# Bolshoy–McNamara–Harrington–Trifonov empirical BMHT wedge model as
# transcribed in Goodsell & Dickerson (1994), Table 1c. Values are degrees.
# The 10 representatives cover the 16 directed dinucleotides by reverse-
# complement equivalence. Complementary orientation reverses tilt only.
_BMHT = {
    "AA": (-6.5,  3.2, 35.62),
    "GA": ( 8.4, -0.3, 27.70),
    "GG": ( 1.2, -1.8, 33.67),
    "AT": ( 6.7,  0.0, 29.80),
    "GC": (-2.1, -4.6, 36.90),
    "TA": ( 2.6,  0.0, 31.50),
    "CA": (-0.9, -0.7, 34.40),
    "AG": (-5.0,  0.0, 40.00),
    "AC": ( 0.9,  0.0, 36.00),
    "CG": ( 1.6,  3.1, 34.50),
}


def _revcomp_dinucleotide(step):
    comp=str.maketrans("ACGT","TGCA")
    return step.translate(comp)[::-1]


def _rotation_x(deg):
    a=math.radians(deg); c,s=math.cos(a),math.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]],float)

def _rotation_y(deg):
    a=math.radians(deg); c,s=math.cos(a),math.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]],float)

def _rotation_z(deg):
    a=math.radians(deg); c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]],float)


def sequence_intrinsic_curvature(sequence, rise_A=3.4, smoothing_window=11):
    """Predict a sequence-directed DNA ground-state path using the BMHT wedge model.

    Returns per-step roll/tilt/twist and an idealized centreline. The model is
    empirical and was fitted to electrophoretic/circularization observations;
    it is not a universal atomistic energy-minimized structure. The adopted
    Euler composition is R_next = R @ Rz(twist) @ Rx(roll) @ Ry(tilt).
    """
    seq="".join(str(sequence).upper().split())
    if len(seq)<2:
        return {"status":"unavailable","reason":"At least two canonical DNA bases are required.","steps":pd.DataFrame(),"path":pd.DataFrame(),"summary":{}}
    if any(base not in "ACGT" for base in seq):
        return {"status":"unavailable","reason":"The BMHT dinucleotide model currently requires an unambiguous A/C/G/T sequence; ambiguous bases are not silently removed.","steps":pd.DataFrame(),"path":pd.DataFrame(),"summary":{}}
    rows=[]; R=np.eye(3); origin=np.zeros(3); path=[origin.copy()]
    for i in range(len(seq)-1):
        din=seq[i:i+2]; rc=_revcomp_dinucleotide(din)
        # Table representatives are explicitly oriented; use the listed
        # representative when present, otherwise its reverse complement.
        key=din if din in _BMHT else rc
        if key not in _BMHT:
            continue
        roll,tilt,twist=_BMHT[key]
        if din!=key: tilt=-tilt
        wedge=math.hypot(roll,tilt)
        R=R @ _rotation_z(twist) @ _rotation_x(roll) @ _rotation_y(tilt)
        origin=origin + R[:,2]*float(rise_A)
        path.append(origin.copy())
        rows.append({"step":i+1,"dinucleotide":din,"model_key":key,"roll_deg":roll,"tilt_deg":tilt,
                     "twist_deg":twist,"wedge_magnitude_deg":wedge,"reverse_complement_orientation":din!=key})
    steps=pd.DataFrame(rows)
    p=np.asarray(path,float)
    curv=_curvature_from_points(p)
    vals=[np.nan]*len(p)
    if not curv.empty:
        # The BEND-style window is a separate macroscopic measure. This simple
        # centreline estimator is retained alongside the local wedge profile.
        w=max(3,int(smoothing_window))
        if w%2==0: w+=1
        half=w//2; vals=[]
        for i in range(len(p)):
            left=max(0,i-half); right=min(len(p)-1,i+half)
            if right-left<2: vals.append(np.nan); continue
            v1=p[i]-p[left]; v2=p[right]-p[i]
            n1,n2=np.linalg.norm(v1),np.linalg.norm(v2)
            if min(n1,n2)<1e-9: vals.append(np.nan); continue
            ang=math.acos(float(np.clip(np.dot(v1,v2)/(n1*n2),-1,1)))
            vals.append(math.degrees(ang))
        curv=curv.rename(columns={"curvature_A_inv":"centerline_curvature_A_inv"})
    path_df=pd.DataFrame(p,columns=["x_A","y_A","z_A"])
    path_df.insert(0,"base_pair_position",np.arange(1,len(path_df)+1))
    path_df["window_bend_deg"]=vals if len(vals)==len(path_df) else np.nan
    path_df["smoothing_window_bp"]=int(smoothing_window)
    return {"status":"available","reason":"Sequence-dependent BMHT wedge-model trajectory generated.","steps":steps,"path":path_df,
            "curvature":curv,"summary":{"model":"Bolshoy–McNamara–Harrington–Trifonov (BMHT), 1991",
            "reference":"Bolshoy et al., PNAS 88:2312–2316 (1991), DOI:10.1073/pnas.88.6.2312; parameter transcription in Goodsell & Dickerson, NAR 22:5497–5503 (1994), Table 1c, DOI:10.1093/nar/22.24.5497",
            "sequence_length":len(seq),"rise_A":float(rise_A),"rotation_convention":"R_next = R @ Rz(twist) @ Rx(roll) @ Ry(tilt)",
            "limitations":"Empirical dinucleotide wedge model. Predicted ground-state tendency, not an atomistic structure, not an MD result, and not a substitute for a sequence- and condition-specific elastic model."}}
