"""Approach 3 - Curves+-style analysis (Lavery et al., 2009; Blanchet et al., 2011).

Re-implementation in Python of:
  * Tsukuba base frames constructed from C1', N9/N1 and C4/C2
    (tau1 = 141.47 deg, tau2 = -54.41 deg, d = 4.702 A), optionally after
    least-squares fitting of a standard base (Curves+ default fit=.t.);
  * intra- and inter-base pair parameters as components of the rotation
    vector (theta * U) and translation in the half-rotation mid-frame;
  * groove widths and depths following Curves+ manta.f: cubic Hermite
    splines through P atoms with circle-based tangents, inter-backbone
    distance matrix, minima along the anti-diagonals, depth measured from
    the width-vector centre to the mid-point of the C8(R)/C6(Y) vector,
    minus wback (2.9 A per backbone) and wbase (3.5 A).

Simplification: Curves+ assigns each width minimum to groove W12 or W21
from the side of its curvilinear helical axis on which the width-vector
centre lies (projection on the pseudo-dyad, uvw(.,1,.) in manta.f). Here the
axis point at each level comes from the screw axes of the two adjacent
base-pair steps (no smoothing), and the pseudo-dyad is the base-pair bD axis
made perpendicular to that local axis. Only the sign of the projection
depends on this choice; the width and depth values themselves do not.
"""
import numpy as np
import pandas as pd

from .geometry import arb_rotation, axis_angle, unit, lsfit
from .structure import STD_BASES

TAU1, TAU2, DREF = 141.47, -54.41, 4.702
BP_COLS = ["Shear", "Stretch", "Stagger", "Buckle", "Propeller", "Opening"]
STEP_COLS = ["Shift", "Slide", "Rise", "Tilt", "Roll", "Twist"]


# Atoms used by Curves+ for fitting (C1', glycosidic N, C4/C2, C8/C6 and ring).
CURVES_FIT_ATOMS = {
    "R": ["C1'", "N9", "C4", "C8", "N1", "C2", "N3", "C5", "C6", "N7"],
    "Y": ["C1'", "N1", "C2", "C6", "N3", "C4", "C5"],
}
_LIB = {}
_LIB_STATE = {"source": "3DNA standard bases (BSD) over the Curves+ fit atoms", "version": 0}


def _parse_library_text(text):
    lib, cur = {}, None
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("R", "Y") and len(parts[0]) == 1:
            cur = parts[0]
            lib[cur] = {}
            continue
        if cur is not None and len(parts) >= 4:
            name = parts[3].strip("'").replace("*", "'")
            lib[cur][name] = tuple(float(x) for x in parts[:3])
    return lib


def load_curves_library(path):
    """Use the base library (standard_b.lib) of a local Curves+ installation.

    ``path`` may be the .lib file, a folder containing it, a Curves+ library
    prefix (e.g. /opt/curves/standard), or the Curves+ source tarball
    (.tar / .tar.gz), from which standard_b.lib is read directly.
    With the library, base-pair and step parameters reproduce Cur+ exactly;
    without it the 3DNA standard bases are fitted over the same atoms."""
    import io
    import tarfile
    from pathlib import Path
    p = Path(str(path)).expanduser()
    text = None
    if p.is_file() and tarfile.is_tarfile(str(p)):
        with tarfile.open(str(p)) as tf:
            member = next((m for m in tf.getmembers() if m.name.endswith("standard_b.lib")), None)
            if member is None:
                raise FileNotFoundError("standard_b.lib not found in " + str(p))
            text = tf.extractfile(member).read().decode()
    else:
        cand = [p, p / "standard_b.lib", Path(str(p) + "_b.lib")]
        f = next((c for c in cand if c.is_file()), None)
        if f is None:
            raise FileNotFoundError("standard_b.lib not found for " + str(p))
        text = f.read_text()
    lib = _parse_library_text(text)
    required = {"A": ("C1'", "N9", "C4", "C8"), "G": ("C1'", "N9", "C4", "C8"),
                "C": ("C1'", "N1", "C2", "C6"), "T": ("C1'", "N1", "C2", "C6")}
    for b, atoms in required.items():
        if b not in lib or any(a not in lib[b] for a in atoms):
            raise ValueError(f"{p}: base {b} missing or incomplete (need atoms {atoms}); "
                             "not a Curves+ standard_b.lib")
    _LIB.clear()
    _LIB.update(lib)
    _LIB_STATE["version"] += 1
    _LIB_STATE["source"] = f"Curves+ standard_b.lib ({p})"
    return sorted(lib)


def reset_library():
    """Go back to the default (3DNA standard bases fitted over the Curves+ atoms)."""
    _LIB.clear()
    _LIB_STATE["version"] += 1
    _LIB_STATE["source"] = "3DNA standard bases (BSD) over the Curves+ fit atoms"


def find_curves_library():
    """Look for a local Curves+ library: env CURVES_STANDARD_LIB, CURVES_LIB
    (prefix), CURVES_HOME, then a few common folders. Returns a path or None."""
    import os
    from pathlib import Path
    cands = []
    for var, suffix in (("CURVES_STANDARD_LIB", ""), ("CURVES_LIB", "_b.lib"), ("CURVES_HOME", "/standard_b.lib")):
        v = os.environ.get(var)
        if v:
            cands.append(v + suffix)
    home = Path.home()
    for base in (home, Path("/opt"), Path("/usr/local"), Path.cwd(), Path.cwd().parent):
        for d in ("curves", "curves+", "Curves+", "cur+", "curves_v3_0nc"):
            cands.append(str(base / d / "standard_b.lib"))
    cands.append(str(Path(__file__).resolve().parent / "data" / "templates" / "standard_b.lib"))
    cands.append(str(Path.cwd() / "standard_b.lib"))
    for c in cands:
        if Path(c).is_file():
            return c
    return None


def library_source():
    return _LIB_STATE["source"]


def _fit_det(ref, res, names):
    """Determinant of the covariance matrix used by Curves+ lsfit.f."""
    B = np.array([ref[n] for n in names])
    D = np.array([res.atoms[n] for n in names])
    u = (B - B.mean(0)).T @ (D - D.mean(0)) / len(names)
    return np.linalg.det(u)


def _fitted_atoms(res):
    """Library atoms superposed on the residue (Curves+ lsfit.f). As in Cur+, the
    fit is skipped (experimental coordinates are used) when |det| of the
    covariance matrix is below 1e-9, which happens for perfectly planar bases such
    as those of idealised fiber models; this rule is applied only with a genuine
    Curves+ library (the planar 3DNA bases would always trigger it)."""
    if getattr(res, "_curves_key", None) != _LIB_STATE["version"] or not hasattr(res, "_curves_fit"):
        res._curves_key = _LIB_STATE["version"]
        ref = _LIB.get(res.base) or STD_BASES[res.base]
        names = [n for n in CURVES_FIT_ATOMS["R" if res.is_purine else "Y"]
                 if n in ref and n in res.atoms]
        if _LIB and abs(_fit_det(ref, res, names)) < 1e-9:
            res._curves_fit = {n: res.atoms[n] for n in ref if n in res.atoms}
            res._curves_skipped = True
        else:
            R, t, rms = lsfit([ref[n] for n in names], [res.atoms[n] for n in names])
            res._curves_fit = {n: R @ np.array(x) + t for n, x in ref.items()}
            res._curves_skipped = False
    return res._curves_fit


def base_frame(res, fit=True):
    """Tsukuba frame (columns bD, bL, bN) and origin bR, Curves+ construction."""
    a = _fitted_atoms(res) if fit else res.atoms
    nname, cname = ("N9", "C4") if res.is_purine else ("N1", "C2")
    c1, n, c = a["C1'"], a[nname], a[cname]
    bN = unit(np.cross(n - c1, c - n))
    if np.dot(bN, res.R[:, 2]) < 0:      # same handedness as the standard frame
        bN = -bN
    v = unit(c1 - n)
    bR = n + DREF * (arb_rotation(bN, TAU1) @ v)
    bL = arb_rotation(bN, TAU2) @ v
    bD = np.cross(bL, bN)
    return np.column_stack([bD, bL, bN]), bR


def rigid_params(F1, o1, F2, o2):
    """Curves+ parameters for the transformation F1 -> F2: returns
    (translations in mid-frame, rotation-vector components in mid-frame, Fm, om)."""
    Rlab = F2 @ F1.T
    U, th = axis_angle(Rlab)
    Fm = arb_rotation(U, th / 2) @ F1
    om = (o1 + o2) / 2
    lam = o2 - o1
    trans = Fm.T @ lam
    rot = th * (Fm.T @ U)
    return trans, rot, Fm, om


class Layout:
    """Curves+ view of a structure: nlev levels, nst strands.
    strands[k][m] is the Residue of strand k at level m (or None);
    idr[k] = +1 if the strand runs 5'->3' with increasing level, -1 otherwise."""

    def __init__(self, strands, idr, names=None):
        self.strands = strands
        self.idr = list(idr)
        self.nst = len(strands)
        self.nlev = len(strands[0])
        self.names = names

    def res(self, k, m):
        return self.strands[k][m]

    def label(self, m):
        r = self.strands[0][m] or next((s[m] for s in self.strands if s[m] is not None), None)
        return "" if r is None else f"{r.base}{r.resseq}"


def as_layout(obj):
    return obj if isinstance(obj, Layout) else obj.layout()


def level_frames(lay, fit=True):
    """Curves+ reference frames ref[m][k] = (F, origin, C8/C6 atom), with the
    sign changes applied in params.f for strands 2..nst (antiparallel strands:
    bL and bN inverted; parallel strands: bD and bL inverted)."""
    ref = [[None] * lay.nst for _ in range(lay.nlev)]
    for k in range(lay.nst):
        for m in range(lay.nlev):
            r = lay.res(k, m)
            if r is None:
                continue
            F, o = base_frame(r, fit)
            F = F.copy()
            if k >= 1:
                if lay.idr[k] < 0:
                    F[:, 1] *= -1
                    F[:, 2] *= -1
                else:
                    F[:, 0] *= -1
                    F[:, 1] *= -1
            a = _fitted_atoms(r) if fit else r.atoms
            c = a["C8"] if r.is_purine else a["C6"]
            ref[m][k] = (F, o, c)
    return ref


def level_mean_frames(lay, ref):
    """upm: mean frame of strands 1 and 2 (half rotation from strand 2 to 1)."""
    out = []
    for m in range(lay.nlev):
        r1, r2 = ref[m][0], (ref[m][1] if lay.nst > 1 else None)
        if r1 is not None and r2 is not None:
            _, _, Fm, om = rigid_params(r2[0], r2[1], r1[0], r1[1])
            out.append((Fm, om))
        else:
            r = next((x for x in ref[m] if x is not None), None)
            out.append((r[0], r[1]) if r else (None, None))
    return out


def _screw(F1, o1, F2, o2):
    """Screw axis between two frames: unit direction U (theta in 0..pi), a point
    on the axis and the rotation angle (deg); None if undefined (screw.f)."""
    Rlab = F2 @ F1.T
    v = o2 - o1
    U, th = axis_angle(Rlab)
    if th < 1e-4 * 180 / np.pi:
        if np.linalg.norm(v) < 1e-3:
            return None
        return unit(v), o1.copy(), 0.0
    t = np.radians(th)
    hdot = np.dot(U, v)
    w = (v - hdot * U) / 2
    p = (o1 + o2) / 2 + np.cross(U, w) / np.tan(t / 2)
    return U, p, th


def helical_axis(lay, ref, upm, nsmooth=4):
    """Curves+ curvilinear helical axis (axis.f + smooth.f).
    Returns per-level (direction, point) arrays, with NaN where undefined."""
    nlev, nst = lay.nlev, lay.nst
    upl = [[] for _ in range(nlev)]
    for k in range(nst):
        for il in range(nlev - 1):
            iu = il + 1
            a, b = ref[il][k], ref[iu][k]
            if a is None or b is None:
                continue
            sc = _screw(a[0], a[1], b[0], b[1])
            if sc is None:
                continue
            U, p, _ = sc
            for lev in (il, iu):
                d = np.dot(upm[lev][1] - p, U)
                upl[lev].append((U, p + d * U))
    d0, p0 = np.full((nlev, 3), np.nan), np.full((nlev, 3), np.nan)
    for i in range(nlev):
        if not upl[i]:
            continue
        U = unit(sum(u for u, _ in upl[i]))
        pm = np.mean([p for _, p in upl[i]], axis=0)
        d0[i] = U
        p0[i] = pm + np.dot(upm[i][1] - pm, U) * U
    w = {0: 1.0}
    for i in range(1, nsmooth + 1):
        w[i] = w[-i] = 1.0 - i * i / (nsmooth + 1.0) ** 2
    dirs, pts = np.full((nlev, 3), np.nan), np.full((nlev, 3), np.nan)
    for i in range(nlev):
        x0 = upm[i][1]
        ua, pa, wt = np.zeros(3), np.zeros(3), 0.0
        for idd in range(-nsmooth, nsmooth + 1):
            s_ = i + idd
            if s_ < 0 or s_ >= nlev or np.isnan(d0[s_, 0]):
                continue
            ua += d0[s_] * w[idd]
            dot = np.dot(x0 - p0[s_], d0[s_])
            pa += (p0[s_] + dot * d0[s_]) * w[idd]
            wt += w[idd]
        if wt == 0:
            continue
        U = unit(ua)
        pa /= wt
        dirs[i] = U
        pts[i] = pa + np.dot(x0 - pa, U) * U
    return dirs, pts


def axis_frames(upm, dirs, pts):
    """uvw: axis frames (dyad, axis x dyad, axis) and axis points."""
    out = []
    for i, (Fm, om) in enumerate(upm):
        U = dirs[i]
        if Fm is None or np.isnan(U[0]):
            out.append((None, None))
            continue
        zm = Fm[:, 2]
        ct = np.clip(np.dot(zm, U), -1, 1)
        th = np.arccos(ct)
        d = Fm[:, 0]
        if abs(th) > 1e-4:
            ax = unit(np.cross(zm, U))
            Rm = arb_rotation(ax, np.degrees(th))
            d = Rm @ Fm[:, 0]
        L = np.cross(U, d)
        out.append((np.column_stack([d, L, U]), pts[i]))
    return out


def _wrap180(x):
    return x - np.sign(x) * 360.0 if abs(x) > 180 else x


def axis_parameters(lay, upm, dirs, pts, uvw):
    """Section (A): Xdisp, Ydisp, Inclin, Tip, axis bend; plus the step
    invert flags of Curves+."""
    n = lay.nlev
    invert = [False] * n
    for i in range(1, n):
        if upm[i][0] is None or upm[i - 1][0] is None:
            continue
        dot = np.dot(upm[i][1] - upm[i - 1][1], upm[i][0][:, 2])
        invert[i - 1] = dot < 0
    if n > 1:
        invert[n - 1] = invert[n - 2]
    rows = []
    for i in range(n):
        Fm, om = upm[i]
        Fa, pa = uvw[i]
        if Fm is None or Fa is None:
            rows.append([i + 1, lay.label(i), *([np.nan] * 5)])
            continue
        dv = om - pa
        ct = np.clip(np.dot(Fm[:, 2], Fa[:, 2]), -1, 1)
        th = np.arccos(ct)
        if abs(th) > 1e-4:
            ux = unit(np.cross(Fm[:, 2], Fa[:, 2]))
        else:
            ux = np.zeros(3)
        theta = -np.degrees(th)
        var = np.zeros(6)
        for j in range(3):
            var[j] = dv @ Fa[:, j]
            var[j + 3] = (theta * ux) @ Fa[:, j]
        if invert[i]:
            var[0], var[3] = -var[0], -var[3]
            var[4] -= 180.0
        var[3], var[4] = _wrap180(var[3]), _wrap180(var[4])
        if i > 0 and not np.isnan(dirs[i - 1, 0]):
            bend = np.degrees(np.arccos(np.clip(np.dot(dirs[i], dirs[i - 1]), -1, 1)))
        else:
            bend = np.nan
        rows.append([i + 1, lay.label(i), var[0], var[1], var[3], var[4], bend])
    df = pd.DataFrame(rows, columns=["level", "base", "Xdisp", "Ydisp", "Inclin", "Tip", "Ax-bend"])
    return df, invert


def bp_parameters(helix, fit=True):
    """Intra-bp parameters of strands 2..nst against strand 1 (section B)."""
    lay = as_layout(helix)
    ref = level_frames(lay, fit)
    return _intra(lay, ref), ref


def _intra(lay, ref, invert=None):
    tabs = []
    for ks in range(1, lay.nst):
        rows = []
        for m in range(lay.nlev):
            a, b = ref[m][0], ref[m][ks]
            if a is None or b is None:
                continue
            tr, rot, Fm, om = rigid_params(b[0], b[1], a[0], a[1])
            v = list(tr) + list(rot)
            if invert is not None and invert[m]:
                v[0], v[3] = -v[0], -v[3]
            v[3], v[4], v[5] = _wrap180(v[3]), _wrap180(v[4]), _wrap180(v[5])
            r1, r2 = lay.res(0, m), lay.res(ks, m)
            rows.append([m + 1, f"{r1.base}-{r2.base}", *v])
        tabs.append(pd.DataFrame(rows, columns=["bp", "pair"] + BP_COLS))
    return tabs[0] if lay.nst == 2 else tabs


def step_parameters(lay, upm, uvw, invert):
    """Section (C): inter-bp parameters from the mean frames (+ H-Ris, H-Twi from axis frames)."""
    rows = []
    for il in range(lay.nlev - 1):
        iu = il + 1
        (F1, o1), (F2, o2) = upm[il], upm[iu]
        if F1 is None or F2 is None:
            continue
        tr, rot, _, _ = rigid_params(F1, o1, F2, o2)
        v = list(tr) + list(rot)
        if invert[il]:
            v[2], v[5] = -v[2], -v[5]
        v = v[:3] + [_wrap180(x) for x in v[3:]]
        hr = ht = np.nan
        (A1, p1), (A2, p2) = uvw[il], uvw[iu]
        if A1 is not None and A2 is not None:
            t2, r2, _, _ = rigid_params(A1, p1, A2, p2)
            hr, ht = t2[2], r2[2]
            if invert[il]:
                hr, ht = -hr, -ht
            ht = _wrap180(ht)
        n1 = lay.label(il)
        names = f"{n1}/{lay.label(iu)}"
        rows.append([il + 1, names, *v, hr, ht])
    return pd.DataFrame(rows, columns=["step", "name"] + STEP_COLS + ["H-Ris", "H-Twi"])


def _circle_tangents(a, b, c):
    """Tangent at b of the circle through a, b, c (manta.f), also at a and c."""
    ra, rb, rc = b - a, c - b, c - a
    th = np.arccos(np.clip(np.dot(rb, rc) / (np.linalg.norm(rb) * np.linalg.norm(rc)), -1, 1))
    e = unit(ra)
    ep = unit(rb - np.dot(e, rb) * e)
    tb = np.cos(th) * e + np.sin(th) * ep
    ta = np.cos(th) * e - np.sin(th) * ep
    bb = np.sqrt(2) * rb / np.linalg.norm(rb)
    tc = (np.outer(bb, bb) - np.eye(3)) @ tb
    return ta, tb, tc


def _backbone_splines(lay, nbac):
    """Cubic Hermite splines through the P atoms of every strand."""
    nlev = lay.nlev
    ntot = nbac * (nlev - 2) + 1
    bkc = []
    for k in range(lay.nst):
        P = [None]
        ms, me = (1, nlev - 1) if lay.idr[k] < 0 else (2, nlev)
        for m in range(ms, me + 1):
            r = lay.res(k, m - 1)
            if r is None:
                continue
            p = r.atoms.get("P")
            if p is None:
                return None, f"No groove analysis: P absent in strand {k + 1} at level {m}"
            P.append(p)
        if len(P) != nlev:
            return None, f"No groove analysis: strand {k + 1} has missing nucleotides"
        T = [None] * nlev
        for l in range(2, nlev - 1):
            ta, tb, tc = _circle_tangents(P[l - 1], P[l], P[l + 1])
            T[l] = tb
            if l == 2:
                T[1] = ta
            if l == nlev - 2:
                T[nlev - 1] = tc
        pts = np.zeros((ntot + 1, 3))
        for i in range(1, ntot + 1):
            r = 1 + (i - 1) / nbac
            l = min(int(r + 1e-9), nlev - 2)
            pl, pu, ul, uu = P[l], P[l + 1], T[l], T[l + 1]
            gl = np.linalg.norm(pu - pl)
            f3 = (3 / gl ** 2) * (pu - pl) - (1 / gl) * (uu + 2 * ul)
            f4 = (-2 / gl ** 3) * (pu - pl) + (1 / gl ** 2) * (uu + ul)
            t = gl * (r - l)
            pts[i] = pl + ul * t + f3 * t ** 2 + f4 * t ** 3
        bkc.append(pts)
    return bkc, "ok"


def grooves(lay, ref, upm, uvw, wback=2.9, wbase=3.5, nbac=10, kwid=100, wmax=52.0):
    """Curves+ groove widths/depths (manta.f) for any number of strands.
    Duplexes give two grooves per level (W12/D12 minor, W21/D21 major);
    for three or four strands one groove per pair of adjacent strands."""
    lay = as_layout(lay)
    nst, nlev = lay.nst, lay.nlev
    if nlev < 4 or nst < 2:
        return pd.DataFrame(), None, "too few levels or strands"
    bkc, msg = _backbone_splines(lay, nbac)
    if bkc is None:
        return pd.DataFrame(), None, msg
    ntot = nbac * (nlev - 2) + 1
    pairs = [(0, 1)] if nst == 2 else [(k, (k + 1) % nst) for k in range(nst)]
    cols, data, vectors = [], {}, []
    for kst, (ksl, ksu) in enumerate(pairs):
        A, B = bkc[ksl][1:], bkc[ksu][1:]
        wid = np.zeros((ntot + 1, ntot + 1))
        wid[1:, 1:] = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
        rows = []
        kop = 0
        for k in range(2, 2 * ntot + 1, nbac):
            kop += 1
            lev = int(1.5 + (kop - 1) * 0.5)
            r_level = 1.5 + (k - 2) / (2 * nbac)
            even = kop % 2 == 0
            if lev > nlev:
                rows.append([r_level, np.nan, np.nan, np.nan, np.nan])
                continue
            if even:
                dax, uax = uvw[lev - 1][1], uvw[lev - 1][0][:, 0] if uvw[lev - 1][0] is not None else None
                a, b = ref[lev - 1][ksl], ref[lev - 1][ksu]
                db = (a[2] + b[2]) / 2 if a and b else None
            else:
                if lev >= nlev:
                    rows.append([r_level, np.nan, np.nan, np.nan, np.nan])
                    continue
                u1, u2 = uvw[lev - 1], uvw[lev]
                dax = (u1[1] + u2[1]) / 2 if u1[1] is not None and u2[1] is not None else None
                uax = u1[0][:, 0] + u2[0][:, 0] if u1[0] is not None and u2[0] is not None else None
                rr = [ref[lev - 1][ksl], ref[lev - 1][ksu], ref[lev][ksl], ref[lev][ksu]]
                db = sum(x[2] for x in rr) / 4 if all(x is not None for x in rr) else None
            if dax is None or db is None or uax is None:
                rows.append([r_level, np.nan, np.nan, np.nan, np.nan])
                continue
            px = (bkc[ksl][k // 2] + bkc[ksu][k // 2]) / 2
            refv = px - dax
            if nst == 2 or np.linalg.norm(refv) < 0.5:
                refv = -uax
            best = [[100.0, 0, 0, np.nan, np.nan], [100.0, 0, 0, np.nan, np.nan]]
            for il in range(int((k - kwid) / 2), int((k + kwid) / 2) + 1):
                i, j = il, k - il
                if not (2 < i < ntot - 1 and 2 < j < ntot - 1):
                    continue
                w = wid[i, j]
                if w < wid[i - 1, j + 1] and w < wid[i + 1, j - 1]:
                    mid = (bkc[ksl][i] + bkc[ksu][j]) / 2
                    rd = np.linalg.norm(mid - db)
                    dot = np.dot(mid - dax, refv)
                    slot = 0 if dot > 0 else 1
                    if w < best[slot][0] and w - 2 * wback < wmax:
                        best[slot] = [w, i, j, w - 2 * wback, rd - wbase]
            rows.append([r_level, best[0][3], best[0][4], best[1][3], best[1][4]])
            for s_ in range(2 if nst == 2 else 1):
                if best[s_][1]:
                    vectors.append((r_level, ksl, s_, bkc[ksl][best[s_][1]], bkc[ksu][best[s_][2]]))
        arr = np.array(rows, dtype=float)
        if nst == 2:
            data = {"level": arr[:, 0], "W12": arr[:, 1], "D12": arr[:, 2],
                    "W21": arr[:, 3], "D21": arr[:, 4]}
        else:
            data.setdefault("level", arr[:, 0])
            nm = f"{ksl + 1}{ksu + 1}"
            data[f"W{nm}"], data[f"D{nm}"] = arr[:, 1], arr[:, 2]
    df = pd.DataFrame(data)
    base = []
    for r in df["level"]:
        base.append(lay.label(int(round(r)) - 1) if abs(r - round(r)) < 1e-6 and 1 <= round(r) <= nlev else "")
    df.insert(1, "base", base)
    return df, {"strands": bkc, "vectors": vectors}, "ok"


# ----------------------------------------------------------------- backbone (section D)
TORSIONS = [("Alpha", ["-O3'", "P", "O5'", "C5'"]), ("Beta", ["P", "O5'", "C5'", "C4'"]),
            ("Gamma", ["O5'", "C5'", "C4'", "C3'"]), ("Delta", ["C5'", "C4'", "C3'", "O3'"]),
            ("Epsil", ["C4'", "C3'", "O3'", "+P"]), ("Zeta", ["C3'", "O3'", "+P", "+O5'"])]
SUGAR_NAMES = ["C3'en", "C4'ex", "O1'en", "C1'ex", "C2'en", "C3'ex", "C4'en", "O1'ex", "C1'en", "C2'ex"]


def dihedral(p1, p2, p3, p4):
    """Torsion angle (deg); sign convention of IUPAC (and of Curves+ torp)."""
    b1, b2, b3 = p2 - p1, p3 - p2, p4 - p3
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return float(np.degrees(np.arctan2(np.dot(unit(b2), np.cross(n1, n2)), np.dot(n1, n2))))


def backbone(lay, bondmax=2.5):
    """Backbone torsions, glycosidic torsion, sugar phase, amplitude and pucker
    for every strand/level (Curves+ backbo.f definitions)."""
    out = []
    for k in range(lay.nst):
        rows = []
        for m in range(lay.nlev):
            r = lay.res(k, m)
            if r is None:
                continue
            up, dn = (m + 1, m - 1) if lay.idr[k] > 0 else (m - 1, m + 1)
            nb = {1: lay.res(k, up) if 0 <= up < lay.nlev else None,
                  -1: lay.res(k, dn) if 0 <= dn < lay.nlev else None, 0: r}
            vals = {}

            def get(tok):
                sh = 1 if tok[0] == "+" else (-1 if tok[0] == "-" else 0)
                name = tok.lstrip("+-")
                res = nb.get(sh)
                return None if res is None else res.atoms.get(name)
            for nm, toks in TORSIONS:
                pts = [get(t) for t in toks]
                ok = all(p is not None for p in pts) and all(
                    np.linalg.norm(pts[j] - pts[j - 1]) <= bondmax for j in (1, 2, 3))
                vals[nm] = dihedral(*pts) if ok else np.nan
            chi_t = ["O4'", "C1'", "N9", "C4"] if r.is_purine else ["O4'", "C1'", "N1", "C2"]
            pts = [get(t) for t in chi_t]
            vals["Chi"] = dihedral(*pts) if all(p is not None for p in pts) else np.nan
            ring = [r.atoms.get(a) for a in ("C1'", "C2'", "C3'", "C4'", "O4'")]
            if all(p is not None for p in ring):
                tt = [dihedral(ring[0], ring[1], ring[2], ring[3]), dihedral(ring[1], ring[2], ring[3], ring[4]),
                      dihedral(ring[2], ring[3], ring[4], ring[0]), dihedral(ring[3], ring[4], ring[0], ring[1]),
                      dihedral(ring[4], ring[0], ring[1], ring[2])]
                a = 0.4 * sum(t * np.cos(np.radians(144 * j)) for j, t in enumerate(tt))
                b = -0.4 * sum(t * np.sin(np.radians(144 * j)) for j, t in enumerate(tt))
                amp = np.hypot(a, b)
                pha = np.degrees(np.arccos(np.clip(a / amp, -1, 1))) if amp > 0 else 0.0
                if b < 0:
                    pha = -pha
                ph2 = pha + 360 if pha < 0 else pha
                vals.update({"Phase": pha, "Ampli": amp, "Puckr": SUGAR_NAMES[int(ph2 / 36)]})
            else:
                vals.update({"Phase": np.nan, "Ampli": np.nan, "Puckr": ""})
            rows.append([m + 1, r.base, *[vals[c] for c in
                         ["Alpha", "Beta", "Gamma", "Delta", "Epsil", "Zeta", "Chi", "Phase", "Ampli", "Puckr"]]])
        out.append(pd.DataFrame(rows, columns=["level", "base", "Alpha", "Beta", "Gamma", "Delta",
                                               "Epsil", "Zeta", "Chi", "Phase", "Ampli", "Puckr"]))
    return out


def analyze(obj, fit=True, wback=2.9, wbase=3.5):
    lay = as_layout(obj)
    ref = level_frames(lay, fit)
    upm = level_mean_frames(lay, ref)
    dirs, pts = helical_axis(lay, ref, upm)
    uvw = axis_frames(upm, dirs, pts)
    axis_df, invert = axis_parameters(lay, upm, dirs, pts, uvw)
    bp = _intra(lay, ref, invert)
    step = step_parameters(lay, upm, uvw, invert)
    g, splines, msg = grooves(lay, ref, upm, uvw, wback, wbase)
    bb = backbone(lay)
    return {"bp": bp, "step": step, "axis": axis_df, "groove": g, "splines": splines,
            "groove_message": msg, "backbone": bb, "layout": lay,
            "frames": [(u[0], u[1]) for u in upm], "axis_dirs": dirs, "axis_points": pts}
