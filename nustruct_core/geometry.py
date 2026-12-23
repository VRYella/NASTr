"""Small vector / rotation utilities shared by the three approaches."""
import numpy as np

EPS = 1e-7


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > EPS else v


def angle_deg(a, b):
    """Unsigned angle (degrees) between two vectors."""
    a, b = unit(a), unit(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def vec_orth(v, ref):
    """Component of v perpendicular to unit vector ref (normalised)."""
    ref = unit(ref)
    return unit(v - np.dot(v, ref) * ref)


def signed_angle(a, b, ref):
    """3DNA vec_ang: angle from a to b after projection onto the plane
    perpendicular to ref; positive when (a x b) points along ref."""
    a, b = vec_orth(a, ref), vec_orth(b, ref)
    ang = angle_deg(a, b)
    return -ang if np.dot(np.cross(a, b), ref) < 0 else ang


def arb_rotation(axis, ang_deg):
    """Rotation matrix for a right-handed rotation of ang_deg about axis."""
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < EPS:
        return np.eye(3)
    x, y, z = axis / n
    t = np.radians(ang_deg)
    c, s = np.cos(t), np.sin(t)
    dc = 1 - c
    return np.array([
        [c + dc * x * x, x * y * dc - z * s, x * z * dc + y * s],
        [x * y * dc + z * s, c + dc * y * y, y * z * dc - x * s],
        [x * z * dc - y * s, y * z * dc + x * s, c + dc * z * z]])


def lsfit(ref_xyz, exp_xyz):
    """Least-squares superposition (Kabsch) of ref onto exp.

    Returns (R, t, rms) with exp ~= R @ ref + t. When ref is a standard base
    in its own reference frame, the columns of R are the frame axes and t is
    the frame origin in the experimental coordinates (as in 3DNA ls_fitting).
    """
    P = np.asarray(ref_xyz, float)
    Q = np.asarray(exp_xyz, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    fitted = (R @ P.T).T + t
    rms = float(np.sqrt(((fitted - Q) ** 2).sum(1).mean()))
    return R, t, rms


def axis_angle(R):
    """Unit rotation axis and angle (degrees, 0..180) of a rotation matrix."""
    tr = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.degrees(np.arccos(tr))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(w) < 1e-9:
        if th < 1e-6:
            return np.array([0.0, 0.0, 1.0]), 0.0
        # 180 degree rotation: axis from the symmetric part
        M = (R + np.eye(3)) / 2
        k = int(np.argmax(np.diag(M)))
        return unit(M[:, k]), 180.0
    return unit(w), float(th)
