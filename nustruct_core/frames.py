"""Validated coordinate frames and rigid-body mathematics for NASTr.

Frame3D uses basis vectors as columns and maps local to laboratory coordinates:
    x_lab = R @ x_local + origin
NUPARMFrame retains native axes without silent orthogonalisation.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

DEFAULT_ATOL = 1e-7

def _v3(value, name="vector"):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return a.copy()

def skew(v):
    x, y, z = _v3(v)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])

def project_to_so3(matrix):
    """Nearest proper rotation in Frobenius norm (SVD projection)."""
    A = np.asarray(matrix, dtype=float)
    if A.shape != (3, 3) or not np.all(np.isfinite(A)):
        raise ValueError("matrix must be finite and 3x3")
    U, _, Vt = np.linalg.svd(A)
    D = np.eye(3); D[2, 2] = np.linalg.det(U @ Vt)
    return U @ D @ Vt

def rotation_exp(rotvec, degrees=False):
    """SO(3) exponential map for an axis-angle rotation vector."""
    w = _v3(rotvec, "rotation vector")
    if degrees: w = np.radians(w)
    theta = float(np.linalg.norm(w)); W = skew(w)
    if theta < 1e-10: return np.eye(3) + W + 0.5 * (W @ W)
    return np.eye(3) + np.sin(theta)/theta*W + (1-np.cos(theta))/theta**2*(W @ W)

def rotation_log(R, degrees=False):
    """Principal SO(3) logarithm as an axis-angle vector (angle <= pi)."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError("rotation matrix must be finite and 3x3")
    if np.linalg.norm(R.T @ R - np.eye(3), ord="fro") > 1e-5 or abs(np.linalg.det(R)-1) > 1e-5:
        raise ValueError("rotation_log requires a proper orthonormal rotation matrix")
    theta = float(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1)))
    if theta < 1e-10:
        out = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/2
    elif abs(np.pi-theta) < 1e-6:
        vals = np.maximum((np.diag(R)+1)/2, 0); k = int(np.argmax(vals)); axis = np.zeros(3)
        axis[k] = np.sqrt(vals[k])
        if axis[k] < 1e-8: axis = np.array([1.,0.,0.])
        else:
            for j in range(3):
                if j != k: axis[j] = (R[j,k]+R[k,j])/(4*axis[k])
        out = theta*axis/np.linalg.norm(axis)
    else:
        axis = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*np.sin(theta))
        out = theta*axis
    return np.degrees(out) if degrees else out

@dataclass(frozen=True)
class GeometryStatus:
    valid: bool
    code: str
    message: str
    metrics: dict = field(default_factory=dict)

@dataclass(frozen=True)
class Frame3D:
    """Right-handed orthonormal frame; R columns are local x/y/z in lab space."""
    R: np.ndarray
    origin: np.ndarray
    label: str = ""
    atol: float = DEFAULT_ATOL
    def __post_init__(self):
        R = np.asarray(self.R, dtype=float); o = _v3(self.origin, "origin")
        if R.shape != (3,3) or not np.all(np.isfinite(R)): raise ValueError("R must be a finite 3x3 matrix")
        orth = float(np.linalg.norm(R.T@R-np.eye(3), ord="fro")); det = float(np.linalg.det(R))
        if orth > self.atol or abs(det-1) > self.atol:
            raise ValueError(f"Frame3D requires SO(3): orthogonality error={orth:.3g}, det={det:.8g}")
        object.__setattr__(self, "R", R.copy()); object.__setattr__(self, "origin", o)
    @property
    def x(self): return self.R[:,0].copy()
    @property
    def y(self): return self.R[:,1].copy()
    @property
    def z(self): return self.R[:,2].copy()
    def to_lab(self, point): return self.origin + self.R @ _v3(point)
    def to_local(self, point): return self.R.T @ (_v3(point)-self.origin)
    def homogeneous(self):
        T=np.eye(4); T[:3,:3]=self.R; T[:3,3]=self.origin; return T
    def transformed(self, R_lab, t_lab):
        Q=np.asarray(R_lab,float); t=_v3(t_lab,"translation")
        return Frame3D(Q@self.R,Q@self.origin+t,self.label,self.atol)
    def relative_to(self, other):
        """Return T_other<-self, mapping self-local coordinates to other-local."""
        return RigidTransform(other.R.T@self.R, other.R.T@(self.origin-other.origin), f"{self.label}->{other.label}")

@dataclass(frozen=True)
class RigidTransform:
    R: np.ndarray
    t: np.ndarray
    label: str = ""
    def __post_init__(self):
        Frame3D(self.R,np.zeros(3),self.label)
        object.__setattr__(self,"R",np.asarray(self.R,float).copy()); object.__setattr__(self,"t",_v3(self.t,"translation"))
    def apply(self,point): return self.R@_v3(point)+self.t
    def homogeneous(self):
        T=np.eye(4); T[:3,:3]=self.R; T[:3,3]=self.t; return T
    def inverse(self): return RigidTransform(self.R.T,-self.R.T@self.t,self.label+"^-1")
    def compose(self,before): return RigidTransform(self.R@before.R,self.R@before.t+self.t)

@dataclass(frozen=True)
class NUPARMFrame:
    """Native NUPARM axes, retained without orthogonalisation."""
    X: np.ndarray; Y: np.ndarray; Z: np.ndarray; origin: np.ndarray; label: str = ""
    def __post_init__(self):
        for n in ("X","Y","Z"): object.__setattr__(self,n,_v3(getattr(self,n),n))
        object.__setattr__(self,"origin",_v3(self.origin,"origin"))
    @property
    def basis(self): return np.column_stack((self.X,self.Y,self.Z))
    @property
    def gram(self): return self.basis.T@self.basis
    @property
    def orthogonality_error(self): return float(np.linalg.norm(self.gram-np.eye(3),ord="fro"))
    @property
    def determinant(self): return float(np.linalg.det(self.basis))
    @property
    def is_orthonormal(self): return self.orthogonality_error<=1e-6 and abs(self.determinant-1)<=1e-6
    def status(self):
        ok=self.is_orthonormal
        return GeometryStatus(ok,"OK" if ok else "NON_ORTHONORMAL_NATIVE_FRAME",
            "Native axes satisfy SO(3) criteria" if ok else "Native NUPARM axes retained as constructed; no rigid-body transform is asserted.",
            {"orthogonality_error":self.orthogonality_error,"determinant":self.determinant})
    def as_rigid_frame(self):
        if not self.is_orthonormal: raise ValueError("NUPARM frame is non-orthonormal; conversion would change native geometry")
        return Frame3D(self.basis,self.origin,self.label)

def frame_status(R, atol=1e-6):
    A=np.asarray(R,float)
    if A.shape!=(3,3) or not np.all(np.isfinite(A)): return GeometryStatus(False,"INVALID_MATRIX","Expected finite 3x3 basis matrix.")
    orth=float(np.linalg.norm(A.T@A-np.eye(3),ord="fro")); det=float(np.linalg.det(A))
    ok=orth<=atol and abs(det-1)<=atol
    return GeometryStatus(ok,"OK" if ok else "DEGENERATE_OR_NON_ORTHONORMAL","Proper orthonormal frame" if ok else "Basis is not a proper orthonormal frame.",
        {"axis_norms":np.linalg.norm(A,axis=0).tolist(),"orthogonality_error":orth,"determinant":det,"condition_number":float(np.linalg.cond(A))})

def safe_unit(v, eps=1e-10):
    a=_v3(v); n=float(np.linalg.norm(a))
    if n<=eps: return None,GeometryStatus(False,"ZERO_LENGTH_VECTOR","Cannot normalise a near-zero vector.",{"norm":n})
    return a/n,GeometryStatus(True,"OK","Vector normalised.",{"norm":n})

def export_helix_frames(helix, results):
    """Create auditable frame and adjacent-transform tables for available engines.

    NUPARM basis matrices are exported verbatim with validity diagnostics. SE(3)
    transforms are emitted only for bases that pass SO(3) validation.
    """
    import pandas as pd
    frame_rows, transform_rows = [], []
    for engine, result in results.items():
        raw = result.get("frames") if isinstance(result, dict) else None
        if raw is None: continue
        converted=[]
        for idx, item in enumerate(raw, 1):
            try:
                if engine == "NUPARM":
                    X,Y,Z,O = item[:4]
                    nf=NUPARMFrame(X,Y,Z,O,f"{engine}:bp{idx}")
                    B=nf.basis; origin=nf.origin; status=nf.status()
                    frame = nf.as_rigid_frame() if nf.is_orthonormal else None
                else:
                    R,O=item[:2]
                    frame=Frame3D(R,O,f"{engine}:bp{idx}")
                    B=frame.R; origin=frame.origin; status=frame_status(B)
                row={"engine":engine,"level":idx,"origin_x_A":origin[0],"origin_y_A":origin[1],"origin_z_A":origin[2],
                     "valid_SO3":status.valid,"status_code":status.code,"orthogonality_error":status.metrics.get("orthogonality_error",np.nan),
                     "determinant":status.metrics.get("determinant",np.nan)}
                for a,axis in enumerate("xyz"):
                    for c,coord in enumerate("xyz"): row[f"{axis}_{coord}"]=B[c,a]
                for r in range(3):
                    for c in range(3): row[f"R{r+1}{c+1}"]=B[r,c]
                frame_rows.append(row); converted.append(frame)
            except (ValueError,TypeError,IndexError) as exc:
                frame_rows.append({"engine":engine,"level":idx,"valid_SO3":False,"status_code":"FRAME_CONSTRUCTION_ERROR","message":str(exc)})
                converted.append(None)
        for idx,(f1,f2) in enumerate(zip(converted[:-1],converted[1:]),1):
            if f1 is None or f2 is None: continue
            try:
                tf=f2.relative_to(f1)  # maps level-(i+1) local coordinates into level-i local coordinates
                T=tf.homogeneous()
                row={"engine":engine,"step":idx,"transform":"T_level_i<-level_i+1","valid_SO3":True}
                for r in range(4):
                    for c in range(4): row[f"T{r+1}{c+1}"]=T[r,c]
                row.update({"rotation_vector_x_rad":rotation_log(tf.R)[0],"rotation_vector_y_rad":rotation_log(tf.R)[1],"rotation_vector_z_rad":rotation_log(tf.R)[2],
                            "rotation_angle_rad":np.linalg.norm(rotation_log(tf.R)),"translation_x_A":tf.t[0],"translation_y_A":tf.t[1],"translation_z_A":tf.t[2]})
                transform_rows.append(row)
            except ValueError:
                continue
    return {"reference_frames":pd.DataFrame(frame_rows),"frame_transforms":pd.DataFrame(transform_rows)}
