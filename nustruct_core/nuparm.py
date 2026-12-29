"""Approach 2 - NUPARM-style analysis (Bansal et al., 1995; Mukherjee et al., 2006).

Re-implementation in Python, following NUPARM (nuparm-Dec16.f) defaults:
  * base normal of each base from successive cross products of ring-atom
    vectors (default "cross-product" method);
  * base-pair frame: N = mean of the two base normals (oriented 5'->3' along
    strand I), Y along the C6(Y)/C8(R) line pointing to strand I, X = Y x N
    normalised (towards the major groove), origin at the C6-C8 mid-point.
    As in NUPARM, Y is not re-orthogonalised to N;
  * local step parameters (subroutine WEGDM): mean z from (X1+X2)x(Y1+Y2),
    Tilt = 2 asin(-Y1.Zm), Roll = 2 asin(X1.Zm), Twist from X x Zm
    projections; Shift/Slide/Rise as projections of the origin displacement
    on Xm, Ym, Zm;
  * local helical parameters: local helix axis from (X1-X2)x(Y1-Y2);
    inclination, tip, helical twist, dz and dx/dy (subroutine SLIDCAL);
  * intra base-pair Propeller and Buckle from the base normals projected
    perpendicular to the y and x axes (subroutine BUCK), the OPENAN angle
    between C6/C8-C1' vectors in the x-y plane, C1'-C1' and C6-C8 distances,
    and the two glycosidic (lambda-type) angles.
NUPARM does not define groove width or depth. Cup and the base-centred
(Mukherjee et al., 2006) intra-pair parameters are not reproduced here.
"""
import numpy as np
import pandas as pd

from .geometry import unit, arb_rotation
from .structure import PURINE_CYCLE, PYRIMIDINE_CYCLE

STEP_COLS = ["Tilt", "Roll", "Twist", "Shift", "Slide", "Rise"]
HEL_COLS = ["Inclination", "Tip", "H-Twist", "dx", "dy", "dz"]
BP_COLS = ["Propeller", "Buckle", "OpenAn", "Lambda1", "Lambda2", "C1'-C1'", "C8-C6"]
DEG = 180.0 / np.pi


NUP_PUR = ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"]   # BASPIC order, C1' excluded
NUP_PYR = ["N1", "C6", "C5", "C4", "N3", "C2"]


def ring_normal(res):
    """Base normal by NUPARM's successive cross-product method (PLANEB,
    default branch): sum of all (yi-yj)x(yk-yj) triple products, each
    oriented along (y1-y2)x(y1-y3), then normalised."""
    names = NUP_PUR if res.is_purine else NUP_PYR
    y = [res.atoms[n] for n in names if n in res.atoms]
    n = len(y)
    s = np.cross(y[0] - y[1], y[0] - y[2])
    ref = s.copy()
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(n):
                if k in (i, j) or (i == 0 and j == 1 and k == 2):
                    continue
                e = np.cross(y[i] - y[j], y[k] - y[j])
                if np.dot(ref, e) < 0:
                    e = -e
                s = s + e
    return unit(s)


def _c68(res):
    return res.atoms["C8"] if res.is_purine else res.atoms["C6"]


def _gly_n(res):
    return res.atoms["N9"] if res.is_purine else res.atoms["N1"]


def _advance(helix):
    """NUPARM orients base normals along the vector between the C1' atoms of
    strand I in consecutive base pairs (possblz in FINDVEC/DIRECX); for the
    last pair the preceding vector is used."""
    c1 = [p.i.atoms["C1'"] for p in helix.pairs]
    d = [c1[k + 1] - c1[k] for k in range(len(c1) - 1)]
    return d + [d[-1]]


def _frame(p, adv):
    n1 = ring_normal(p.i)
    n2 = ring_normal(p.j)
    if np.dot(n1, adv) < 0:
        n1 = -n1
    if np.dot(n2, adv) < 0:
        n2 = -n2
    Z = unit(n1 + n2)
    c1, c2 = _c68(p.i), _c68(p.j)
    Y = unit(c1 - c2)                      # C6-C8 line, towards strand I (not
    X = unit(np.cross(Y, Z))               # made orthogonal to Z, as in NUPARM)
    return (X, Y, Z, (c1 + c2) / 2, n1, n2)


def bp_frames(helix):
    """NUPARM base-pair axes (X, Y, Z, origin, n1, n2) for every pair, oriented
    with the advance vector of its own step."""
    adv = _advance(helix)
    return [_frame(p, a) for p, a in zip(helix.pairs, adv)]


def step_frames(helix):
    """Frames for step k: both base pairs oriented along the C1'(I) vector of that step."""
    adv = _advance(helix)
    out = []
    for k in range(helix.nbp - 1):
        out.append((_frame(helix.pairs[k], adv[k]), _frame(helix.pairs[k + 1], adv[k])))
    return out


def _signed_proj_angle(a, b, axis):
    """BUCK: angle between a and b after projection perpendicular to axis,
    signed by the cross-product rule of NUPARM."""
    p4, p5 = np.cross(axis, a), np.cross(axis, b)
    val = np.degrees(np.arccos(np.clip(np.dot(unit(p4), unit(p5)), -1, 1)))
    if np.dot(np.cross(p4, p5), axis) > 0:
        val = -val
    return val


def intra_bp(helix, frames):
    rows = []
    for k, (p, (X, Y, Z, O, n1, n2)) in enumerate(zip(helix.pairs, frames), 1):
        prop = _signed_proj_angle(n1, n2, Y)
        buck = _signed_proj_angle(n1, n2, X)
        c1a, c1b = p.i.atoms["C1'"], p.j.atoms["C1'"]
        ca, cb = _c68(p.i), _c68(p.j)
        va, vb = c1a - ca, c1b - cb
        va_p, vb_p = va - np.dot(va, Z) * Z, vb - np.dot(vb, Z) * Z
        openan = np.degrees(np.arccos(np.clip(np.dot(unit(va_p), unit(vb_p)), -1, 1)))
        lam1 = np.degrees(np.arccos(np.clip(np.dot(unit(_gly_n(p.i) - c1a), unit(c1b - c1a)), -1, 1)))
        lam2 = np.degrees(np.arccos(np.clip(np.dot(unit(_gly_n(p.j) - c1b), unit(c1a - c1b)), -1, 1)))
        rows.append([k, f"{p.i.base}:{p.j.base}", prop, buck, openan, lam1, lam2,
                     np.linalg.norm(c1a - c1b), np.linalg.norm(ca - cb)])
    return pd.DataFrame(rows, columns=["bp", "pair"] + BP_COLS)


def wegdm(f1, f2):
    """Port of NUPARM WEGDM + SLIDCAL for one step."""
    X1, Y1, _, O1 = f1[:4]
    X2, Y2, _, O2 = f2[:4]
    bmn = O2 - O1
    # ---- local helix axis and helical parameters
    Zh = unit(np.cross(X1 - X2, Y1 - Y2))
    if np.dot(Zh, f1[2] + f2[2]) < 0:
        Zh = -Zh
    y1, y2 = unit(np.cross(X1, Zh)), unit(np.cross(X2, Zh))   # NUPARM CROSS returns unit vectors
    ang = np.dot(y1, y2)
    htw = np.degrees(np.arccos(np.clip(ang, -1, 1)))
    if np.dot(np.cross(y1, y2), Zh) < 0:
        htw = -htw
    inc = np.degrees(np.arcsin(np.clip(np.dot(Y1, Zh), -1, 1)))
    tip = -np.degrees(np.arcsin(np.clip(np.dot(X1, Zh), -1, 1)))
    dz = np.dot(bmn, Zh)
    # ---- local step parameters
    Zm = unit(np.cross(X1 + X2, Y1 + Y2))
    Xm, Ym = unit(X1 + X2), unit(Y1 + Y2)
    tilt = 2 * np.degrees(np.arcsin(np.clip(-np.dot(Y1, Zm), -1, 1)))
    roll = 2 * np.degrees(np.arcsin(np.clip(np.dot(X1, Zm), -1, 1)))
    shift, slide, rise = np.dot(Xm, bmn), np.dot(Ym, bmn), np.dot(Zm, bmn)
    y1, y2 = unit(np.cross(X1, Zm)), unit(np.cross(X2, Zm))
    tw = np.degrees(np.arccos(np.clip(np.dot(y1, y2), -1, 1)))
    if np.dot(np.cross(y1, y2), Zm) < 0:
        tw = -tw
    # ---- SLIDCAL: local helical dx, dy, dz from inclination, tip, twist
    r_, t_, w_ = np.radians(tip), np.radians(inc), np.radians(tw)
    cy, cx, sy, sx = np.cos(r_), np.cos(t_), np.sin(-r_), np.sin(t_)
    ct, st = np.cos(w_), np.sin(w_)
    A = np.array([[2 * cx * st, 0.0, 2 * sx],
                  [0.0, -2 * cy * st, 2 * sy],
                  [-2 * cy * sx * st, 2 * cx * sy * st, cx * cy * (1 + ct)]])
    DX = np.sqrt(2 * (1 + ct + sx * sx * (1 - ct)))
    DY = np.sqrt(2 * (1 + ct + sy * sy * (1 - ct)))
    B = np.array([slide * DY, shift * DX, rise * DX * DY / 2])
    try:
        D = np.linalg.inv(A) @ B
    except np.linalg.LinAlgError:
        D = np.full(3, np.nan)
    return [tilt, roll, tw, shift, slide, rise], [inc, tip, htw, D[0], D[1], dz]


# ---------------------------------------------------------------- base-centred (BL) parameters
BL_COLS = ["Buckle", "Open", "Propel", "Stagger", "Shear", "Stretch"]
_PUR_BS = ["N9", "C8", "N7", "C6", "C5", "C4", "N3", "C2", "N1"]
_PYR_BS = ["N1", "C6", "C5", "C4", "N3", "C2"]


def _cross_normal(res, names):
    y = [res.atoms[n] for n in names if n in res.atoms]
    n = len(y)
    s = np.cross(y[0] - y[1], y[0] - y[2])
    ref = s.copy()
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(n):
                if k in (i, j) or (i == 0 and j == 1 and k == 2):
                    continue
                e = np.cross(y[i] - y[j], y[k] - y[j])
                s = s + (e if np.dot(ref, e) >= 0 else -e)
    return unit(s)


def base_axes_bl(res):
    """Base-centred axes of Mukherjee et al. (2006), Watson-Crick face
    (subroutine FINDYBS): origin at N1 (purine) / N3 (pyrimidine), Y from the
    origin to N6/O6 (R) or O4/N4 (Y), X = ring normal oriented by the
    N9/C6 reference vector."""
    a = res.atoms
    if res.is_purine:
        yo_n, ref_n, cand, names = "N1", "N9", ("N6", "O6", "S6"), _PUR_BS
    else:
        yo_n, ref_n, cand, names = "N3", "C6", ("O4", "N4", "S4"), _PYR_BS
    yp_n = next((c for c in cand if c in a), None)
    if yo_n not in a or ref_n not in a or yp_n is None:
        return None
    yo, ref, yp = a[yo_n], a[ref_n], a[yp_n]
    xch = yo - ref
    Y = unit(yp - yo)
    n = _cross_normal(res, names)
    z = np.cross(n, Y)
    if np.dot(z, xch) / np.linalg.norm(xch) > 0:
        n = -n
    return n, Y, yo


def wegdmbs(X, Y, bm):
    """WEGDMbs: returns [wtilt, -wroll, twist, cnew, -slide, tslide]."""
    Xm, Ym = X[0] + X[1], Y[0] + Y[1]
    Z = unit(np.cross(Xm, Ym))
    Xm, Ym = unit(Xm), unit(Ym)
    tl2 = -np.dot(Y[0], Z)
    rl2 = np.dot(X[0], Z)
    wtilt = 2 * np.degrees(np.arcsin(np.clip(tl2, -1, 1)))
    wroll = 2 * np.degrees(np.arcsin(np.clip(rl2, -1, 1)))
    cnew, tslide, slide = np.dot(Xm, bm), np.dot(bm, Z), np.dot(bm, Ym)
    y1, y2 = unit(np.cross(X[0], Z)), unit(np.cross(X[1], Z))
    ang = np.degrees(np.arccos(np.clip(np.dot(y1, y2), -1, 1)))
    if np.dot(np.cross(y1, y2), Z) < 0:
        ang = -ang
    return [wtilt, -wroll, ang, cnew, -slide, tslide]


def bl_parameters(helix):
    rows = []
    for k, p in enumerate(helix.pairs, 1):
        b1, b2 = base_axes_bl(p.i), base_axes_bl(p.j)
        if b1 is None or b2 is None:           # atoms of the Watson-Crick edge missing
            rows.append([k, f"{p.i.base}:{p.j.base}"] + [np.nan] * 6)
            continue
        (n1, y1, o1), (n2, y2, o2) = b1, b2
        par = wegdmbs([-n1, n2], [y1, y2], o2 - o1)
        rows.append([k, f"{p.i.base}:{p.j.base}", par[1], par[0], par[2], par[3], par[4], par[5]])
    df = pd.DataFrame(rows, columns=["bp", "pair"] + BL_COLS)
    return df


def cup_from_bl(bl):
    """Cup = difference of successive base-centred Buckle values."""
    b = bl["Buckle"].values
    return b[1:] - b[:-1]


# ---------------------------------------------------------------- global helical parameters
GL_COLS = ["Inclin", "Tip", "Twist", "dx", "dy", "dz"]


def _dxdy(O, Y):
    y2 = Y[0] ** 2 + Y[1] ** 2
    grad = Y[1] / Y[0]
    anum = O[1] - grad * O[0]
    dx = -Y[0] * anum / np.sqrt(y2)
    x1 = -anum * Y[0] * Y[1] / y2
    y1 = Y[0] ** 2 * anum / y2
    dy = np.hypot(x1 - O[0], y1 - O[1])
    el, em = (x1 - O[0]) / dy, (y1 - O[1]) / dy
    if el * Y[0] + em * Y[1] > 0:
        dy = -dy
    return dx, dy


def global_parameters(helix, frames=None, hel=None, orient=True):
    """NUPARM global helical parameters (subroutine GLOBAL) after reorienting
    the molecule so that the best line through the local helix origins
    (option -orient O) coincides with the z axis. Returns (DataFrame, axis)."""
    frames = frames or bp_frames(helix)
    hel = hel if hel is not None else analyze(helix)["helical"]
    nbp = helix.nbp
    X = np.array([f[0] for f in frames])
    Y = np.array([f[1] for f in frames])
    O = np.array([f[3] for f in frames])
    horig = np.array([O[k] - hel["dx"].iloc[k] * X[k] - hel["dy"].iloc[k] * Y[k]
                      for k in range(nbp - 1)])
    c = horig.mean(0)
    u, s_, vt = np.linalg.svd(horig - c)
    dc = vt[0]
    if np.dot(dc, horig[-1] - horig[0]) < 0:
        dc = -dc
    if orient:
        zax = np.array([0.0, 0.0, 1.0])
        ang = np.degrees(np.arccos(np.clip(dc[2], -1, 1)))
        ax = np.cross(dc, zax)
        R = arb_rotation(ax, ang) if np.linalg.norm(ax) > 1e-9 else np.eye(3)
        X, Y, O, horig = X @ R.T, Y @ R.T, O @ R.T, horig @ R.T
        shift = horig[:, :2].mean(0)
        O = O.copy()
        O[:, :2] -= shift
    rows = []
    for k in range(nbp):
        a = min(k, nbp - 2)
        i1, i2 = a, a + 1
        dx, dy = _dxdy(O[k], Y[k])
        incl = np.degrees(np.arcsin(np.clip(Y[k][2], -1, 1)))
        tip = np.degrees(np.arcsin(np.clip(-X[k][2], -1, 1)))
        if k < nbp - 1:
            h = abs(O[k][2] - O[k + 1][2])
            y1 = Y[k][:2] / np.hypot(*Y[k][:2])
            y2 = Y[k + 1][:2] / np.hypot(*Y[k + 1][:2])
            tw = np.degrees(np.arccos(np.clip(np.dot(y1, y2), -1, 1)))
            if y1[0] * y2[1] - y1[1] * y2[0] < 0:
                tw = -tw
        else:
            h = tw = np.nan
        p = helix.pairs[k]
        rows.append([k + 1, f"{p.i.base}:{p.j.base}", incl, tip, tw, dx, dy, h])
    return pd.DataFrame(rows, columns=["bp", "pair"] + GL_COLS), dc


def analyze(helix):
    frames = bp_frames(helix)
    steps, hel = [], []
    for k, (f1, f2) in enumerate(step_frames(helix)):
        p, q = helix.pairs[k], helix.pairs[k + 1]
        name = f"{p.i.base}{q.i.base}/{q.j.base}{p.j.base}"
        s, h = wegdm(f1, f2)
        steps.append([k + 1, name, *s])
        hel.append([k + 1, name, *h])
    step_df = pd.DataFrame(steps, columns=["step", "name"] + STEP_COLS)
    hel_df = pd.DataFrame(hel, columns=["step", "name"] + HEL_COLS)
    bl = bl_parameters(helix)
    step_df["Cup"] = cup_from_bl(bl)
    out = {"step": step_df, "helical": hel_df, "bp": intra_bp(helix, frames),
           "bl": bl, "frames": frames}
    if helix.nbp >= 4:
        out["global"], out["global_axis"] = global_parameters(helix, frames, hel_df)
    return out
