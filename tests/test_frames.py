import numpy as np
import pytest
from nustruct_core.frames import (Frame3D, NUPARMFrame, RigidTransform,
    rotation_exp, rotation_log, frame_status, safe_unit, export_helix_frames)


def test_exp_log_roundtrip():
    w=np.array([0.23,-0.41,0.17])
    R=rotation_exp(w)
    assert np.allclose(rotation_exp(rotation_log(R)),R,atol=1e-10)
    assert np.allclose(rotation_log(R),w,atol=1e-10)


def test_rotation_degrees_and_pi_case():
    R=rotation_exp([0,0,180],degrees=True)
    w=rotation_log(R,degrees=True)
    assert np.isclose(np.linalg.norm(w),180,atol=1e-5)
    assert np.allclose(rotation_exp(w,degrees=True),R,atol=1e-7)


def test_frame_roundtrip_and_homogeneous():
    R=rotation_exp([0.2,0.1,-0.3]); f=Frame3D(R,[4,-2,7],"f")
    p=np.array([1.2,-3.4,2.1])
    assert np.allclose(f.to_local(f.to_lab(p)),p)
    assert np.allclose(f.homogeneous()[:3,:3],R)


def test_global_rigid_motion_does_not_change_relative_transform():
    f1=Frame3D(rotation_exp([.1,.2,0]),[1,2,3],"1")
    f2=Frame3D(rotation_exp([-.2,.1,.3]),[4,1,2],"2")
    Q=rotation_exp([.4,-.1,.2]); t=np.array([12.,-4.,2.])
    a=f2.relative_to(f1); b=f2.transformed(Q,t).relative_to(f1.transformed(Q,t))
    assert np.allclose(a.homogeneous(),b.homogeneous(),atol=1e-10)


def test_reversing_step_order_gives_inverse_transform():
    f1=Frame3D(rotation_exp([.1,.2,.0]),[0,0,0])
    f2=Frame3D(rotation_exp([-.2,.1,.3]),[1,2,3])
    forward=f2.relative_to(f1); reverse=f1.relative_to(f2)
    assert np.allclose(reverse.homogeneous(),forward.inverse().homogeneous(),atol=1e-10)
    assert np.allclose(rotation_log(reverse.R),-rotation_log(forward.R),atol=1e-9)


def test_nonorthogonal_nuparm_frame_is_preserved_and_not_promoted():
    f=NUPARMFrame([1,0,0],[.2,1,0],[0,0,1],[0,0,0])
    assert not f.is_orthonormal
    assert np.isclose(f.basis[0,1],.2)
    with pytest.raises(ValueError): f.as_rigid_frame()


def test_degenerate_frame_and_vector_report_invalid():
    status=frame_status(np.zeros((3,3)))
    assert not status.valid
    v,s=safe_unit([0,0,0])
    assert v is None and not s.valid


def test_transform_inverse_and_composition():
    a=RigidTransform(rotation_exp([.1,.2,.3]),[1,2,3])
    p=np.array([2.,-1.,4.])
    assert np.allclose(a.inverse().apply(a.apply(p)),p)
    ident=a.inverse().compose(a)
    assert np.allclose(ident.homogeneous(),np.eye(4),atol=1e-10)


def test_strand_orientation_reversal_preserves_scalar_transform_invariants():
    # A 180-degree reorientation of the local y/z axes is a proper rotation.
    # Applying it consistently to both frames changes component signs/basis,
    # but cannot change the physical translation length or rotation angle.
    S=np.diag([1.,-1.,-1.])
    f1=Frame3D(rotation_exp([.1,.2,.0]),[0,0,0])
    f2=Frame3D(rotation_exp([-.2,.1,.3]),[1,2,3])
    a=f2.relative_to(f1)
    f1r=Frame3D(f1.R@S,f1.origin); f2r=Frame3D(f2.R@S,f2.origin)
    b=f2r.relative_to(f1r)
    assert np.isclose(np.linalg.norm(a.t),np.linalg.norm(b.t),atol=1e-10)
    assert np.isclose(np.linalg.norm(rotation_log(a.R)),np.linalg.norm(rotation_log(b.R)),atol=1e-10)


def test_frame_export_keeps_nonorthogonal_nuparm_but_omits_se3_transform():
    from nustruct_core.frames import export_helix_frames
    class DummyHelix:
        pairs=[object(),object()]
    R=np.eye(3)
    nup=[([1,0,0],[.2,1,0],[0,0,1],[0,0,0],None,None),
         ([1,0,0],[.2,1,0],[0,0,1],[0,0,3.4],None,None)]
    out=export_helix_frames(DummyHelix(),{"NUPARM":{"frames":nup}})
    assert len(out["reference_frames"])==2
    assert not out["reference_frames"]["valid_SO3"].any()
    assert out["frame_transforms"].empty


def test_reference_frame_explorer_handles_exported_frames():
    import pandas as pd
    from visualization import reference_frame_explorer, frame_transform_report
    rows=[]
    for level, origin in [(1,(0,0,0)),(2,(0,0,3.4))]:
        row={"engine":"3DNA","level":level,"origin_x_A":origin[0],"origin_y_A":origin[1],"origin_z_A":origin[2],
             "valid_SO3":True,"orthogonality_error":0.0,"determinant":1.0}
        R=np.eye(3)
        for a,axis in enumerate("xyz"):
            for c,coord in enumerate("xyz"): row[f"{axis}_{coord}"]=R[c,a]
        for i in range(3):
            for j in range(3): row[f"R{i+1}{j+1}"]=R[i,j]
        rows.append(row)
    T=np.eye(4); T[2,3]=3.4
    tr={"engine":"3DNA","step":1,"transform":"T_level_i<-level_i+1"}
    for i in range(4):
        for j in range(4): tr[f"T{i+1}{j+1}"]=T[i,j]
    ft={"reference_frames":pd.DataFrame(rows),"frame_transforms":pd.DataFrame([tr])}
    fig=reference_frame_explorer(ft,"3DNA",1)
    assert fig is not None and len(fig.data)>=4
    assert frame_transform_report(ft,"3DNA",1) is not None
