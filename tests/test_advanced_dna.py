import numpy as np
from advanced_dna_analysis import (
    _curvature_from_points, sequence_intrinsic_curvature,
    advanced_dna_report,
)
from engine import run_analysis


def test_discrete_curvature_straight_and_circle_like():
    straight=np.array([[0.,0,0],[1,0,0],[2,0,0],[3,0,0]])
    d=_curvature_from_points(straight)
    assert np.allclose(d.curvature_A_inv,0.0,atol=1e-10)
    curved=np.array([[1.,0,0],[0,1,0],[-1,0,0]])
    dc=_curvature_from_points(curved)
    assert dc.curvature_A_inv.iloc[0] > 0


def test_bmht_sequence_model_has_complete_step_profile_and_path():
    out=sequence_intrinsic_curvature("AACGTT")
    assert out["status"]=="available"
    assert len(out["steps"])==5
    assert sequence_intrinsic_curvature("ACNTG")["status"]=="unavailable"
    assert len(out["path"])==6
    assert {"roll_deg","tilt_deg","twist_deg","wedge_magnitude_deg"}.issubset(out["steps"].columns)
    # Reverse-complement orientation retains roll/twist and reverses tilt.
    a=sequence_intrinsic_curvature("GA")["steps"].iloc[0]
    b=sequence_intrinsic_curvature("TC")["steps"].iloc[0]
    assert a.roll_deg==b.roll_deg and a.twist_deg==b.twist_deg
    assert a.tilt_deg==-b.tilt_deg
    from itertools import product
    from advanced_dna_analysis import _BMHT, _revcomp_dinucleotide
    for din in map("".join,product("ACGT",repeat=2)):
        key=din if din in _BMHT else _revcomp_dinucleotide(din)
        assert key in _BMHT


def test_single_static_model_does_not_claim_dynamic_or_stiffness():
    r=run_analysis("examples/1bna.pdb",dna_only=True,curves_fit=False,multiplexes=False)
    report=advanced_dna_report("examples/1bna.pdb",r)
    assert report["intrinsic_curvature"]["status"]=="available"
    assert report["ensemble"]["status"]=="unavailable"
    assert report["ensemble"]["stiffness"].empty
    assert report["coverage"].loc[report["coverage"].component=="Dynamic flexibility","status"].iloc[0]=="unavailable"
    assert report["grooves"].select_dtypes("number").drop(columns=["helix","level"],errors="ignore").notna().any().any()


def test_multimodel_ensemble_produces_rmsf_and_covariance(tmp_path):
    from advanced_dna_analysis import ensemble_dynamics
    source=(__import__('pathlib').Path(__file__).parents[1]/"examples"/"1bna.pdb").read_text().splitlines()
    lines=[]
    for model,amp in ((1,0.0),(2,0.025),(3,0.05),(4,0.035)):
        lines.append(f"MODEL     {model:4d}")
        atom_index=0
        for line in source:
            if line.startswith(("ATOM  ","HETATM")):
                atom_index+=1
                x,y,z=float(line[30:38]),float(line[38:46]),float(line[46:54])
                dx=amp*np.sin(atom_index*0.71); dy=amp*np.cos(atom_index*0.43); dz=amp*np.sin(atom_index*0.31)
                line=line[:30]+f"{x+dx:8.3f}{y+dy:8.3f}{z+dz:8.3f}"+line[54:]
                lines.append(line)
        lines.append("ENDMDL")
    lines.append("END")
    path=tmp_path/"ensemble.pdb"
    path.write_text("\n".join(lines)+"\n")
    result=ensemble_dynamics(str(path))
    assert result["status"]=="available"
    assert len(result["rmsf"])>0
    assert result["stiffness"].shape[0]==6
    assert result["covariance"].shape==(6,6)
    assert result["stiffness_matrix"].shape==(6,6)
