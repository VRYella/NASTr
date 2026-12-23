"""Approach 1 - 3DNA-style analysis (Lu & Olson, 2003, 2008).

Re-implementation in Python of:
  * base reference frames by least-squares fitting of standard bases
    (ring atoms only; frames of strand II bases have y and z reversed);
  * local base-pair and base-pair step parameters with the CEHS scheme
    (3DNA bpstep_par; El Hassan & Calladine, 1995; Lu et al., 1997);
  * minor/major groove widths from direct and refined P-P distances
    (3DNA groove_width; El Hassan & Calladine, 1998, appendix).
3DNA does not define groove depth.
"""
import numpy as np
import pandas as pd

from .geometry import arb_rotation, signed_angle, angle_deg, EPS, unit

BP_COLS = ["Shear", "Stretch", "Stagger", "Buckle", "Propeller", "Opening"]
STEP_COLS = ["Shift", "Slide", "Rise", "Tilt", "Roll", "Twist"]


def bpstep_par(r1, o1, r2, o2):
    """3DNA bpstep_par. r = 3x3 frame (columns x,y,z). Returns (pars, mst, morg)
    with pars = [shift, slide, rise, tilt, roll, twist] (or the bp analogues)."""
    t1, t2 = r1[:, 2], r2[:, 2]
    hinge = np.cross(t1, t2)
    rolltilt = angle_deg(t1, t2)
    if np.linalg.norm(hinge) < EPS and (abs(rolltilt - 180) < EPS or rolltilt < EPS):
        hinge = r1[:, 0] + r2[:, 0] + r1[:, 1] + r2[:, 1]
    para2 = arb_rotation(hinge, -0.5 * rolltilt) @ r2
    para1 = arb_rotation(hinge, 0.5 * rolltilt) @ r1
    mstz = para2[:, 2]
    twist = signed_angle(para1[:, 1], para2[:, 1], mstz)
    msty = arb_rotation(mstz, 0.5 * twist) @ unit(para1[:, 1] - np.dot(para1[:, 1], mstz) * mstz)
    mstx = np.cross(msty, mstz)
    mst = np.column_stack([mstx, msty, mstz])
    morg = (o1 + o2) / 2
    d = o2 - o1
    shift, slide, rise = mst.T @ d
    phi = np.radians(signed_angle(hinge, msty, mstz))
    roll = rolltilt * np.cos(phi)
    tilt = rolltilt * np.sin(phi)
    return np.array([shift, slide, rise, tilt, roll, twist]), mst, morg


HEL_COLS = ["X-disp", "Y-disp", "h-Rise", "Incl", "Tip", "h-Twist"]


def helical_par(r1, o1, r2, o2):
    """3DNA helical_par: local helical parameters of one step
    [X-disp, Y-disp, h-Rise, Inclination, Tip, h-Twist]."""
    t1 = r2[:, 0] - r1[:, 0]
    t2 = r2[:, 1] - r1[:, 1]
    ax = np.cross(t1, t2)
    vlen = np.linalg.norm(ax)
    ax = np.array([0.0, 0.0, 1.0]) if vlen < 1e-7 else ax / vlen
    z1, z2 = r1[:, 2], r2[:, 2]
    tipinc1 = angle_deg(ax, z1)
    hinge1 = np.cross(ax, z1)
    r1h = arb_rotation(hinge1, -tipinc1) @ r1
    tipinc2 = angle_deg(ax, z2)
    hinge2 = np.cross(ax, z2)
    r2h = arb_rotation(hinge2, -tipinc2) @ r2
    htwist = signed_angle(r1h[:, 1], r2h[:, 1], ax)
    d = o2 - o1
    hrise = np.dot(d, ax)
    phi = np.radians(signed_angle(hinge1, r1h[:, 1], ax))
    tip = tipinc1 * np.cos(phi)
    incl = tipinc1 * np.sin(phi)
    perp = d - hrise * ax
    if abs(htwist) < 0.05:
        o1h = o1 + 0.5 * perp
    else:
        v = perp - np.dot(perp, ax) * ax
        rot = arb_rotation(ax, 90 - htwist / 2) @ v
        o1h = o1 + 0.5 * np.linalg.norm(perp) / np.sin(np.radians(htwist / 2)) * unit(rot)
    t = o1 - o1h
    xd, yd = t @ r1h[:, 0], t @ r1h[:, 1]
    return np.array([xd, yd, hrise, incl, tip, htwist])


def helical_parameters(helix, frames):
    rows = []
    for k in range(helix.nbp - 1):
        (r1, o1), (r2, o2) = frames[k], frames[k + 1]
        p, q = helix.pairs[k], helix.pairs[k + 1]
        rows.append([k + 1, f"{p.i.base}{q.i.base}/{q.j.base}{p.j.base}", *helical_par(r1, o1, r2, o2)])
    return pd.DataFrame(rows, columns=["step", "name"] + HEL_COLS)


def strand2_frame(res, res_I=None):
    """Frame of the strand II base: y and z are reversed when its z axis points
    opposite to that of the strand I base (3DNA ref_frames); parallel pairs
    keep the fitted frame."""
    R = res.R.copy()
    if res_I is None or np.dot(res_I.R[:, 2], R[:, 2]) < 0:
        R[:, 1] *= -1
        R[:, 2] *= -1
    return R


WC_LIST = ("AT", "TA", "AU", "UA", "GC", "CG", "IC", "CI")   # 3DNA WC_LIST (check_wc_wobble_pair)


def _wc_info(pair, rI, oI, rII, oII, reversed_):
    """3DNA check_Watson_Crick/check_wc_wobble_pair: 0, 1 (wobble-type) or 2 (Watson-Crick)."""
    if not (reversed_ and np.dot(rI[:, 0], rII[:, 0]) > 0 and np.dot(rI[:, 1], rII[:, 1]) > 0):
        return 0
    pars, _, _ = bpstep_par(rII, oII, rI, oI)
    shear, stretch, opening = pars[0], pars[1], pars[5]
    bpid = 0
    if abs(stretch) > 2.0 or abs(opening) > 60:
        return 0
    if 1.8 <= abs(shear) <= 2.8:
        bpid = 1
    if abs(shear) <= 1.8 and (pair.i.base + pair.j.base) in WC_LIST:
        bpid = 2
    return bpid


def base_frames(helix):
    """Per-pair strand I / strand II frames as used by 3DNA analyze: strand II y and z are
    reversed when its z axis opposes that of strand I, and when every base of a
    helix points against the direction of advance (Z-DNA, helices listed
    against their frames) all frames are rotated by 180 deg about y (x and z
    negated), exactly as in 3DNA ref_frames."""
    n = helix.nbp
    RI = [p.i.R.copy() for p in helix.pairs]
    OI = [p.i.o for p in helix.pairs]
    RII, OII, rev = [], [p.j.o for p in helix.pairs], []
    for p in helix.pairs:
        R = p.j.R.copy()
        r = bool(np.dot(p.i.R[:, 2], R[:, 2]) < 0)
        if r:
            R[:, 1] *= -1
            R[:, 2] *= -1
        RII.append(R)
        rev.append(r)
    wc = [_wc_info(p, RI[k], OI[k], RII[k], OII[k], rev[k]) for k, p in enumerate(helix.pairs)]
    ib = ik = 0
    for R, O in ((RI, OI), (RII, OII)):
        orgi = np.zeros(3)
        for j in range(n):
            if j < n - 1:
                orgi = O[j + 1] - O[j]
            ik += 1
            if np.dot(orgi, R[j][:, 2]) < 0 and wc[j]:
                ib += 1
    flipped = bool(ib and ib == ik)
    if flipped:
        for R in (RI, RII):
            for j in range(n):
                R[j][:, 0] *= -1
                R[j][:, 2] *= -1
    return RI, OI, RII, OII, wc, flipped


def base_pair_frames(helix):
    """Base-pair (middle) frames and the six bp parameters."""
    RI, OI, RII, OII, wc, flipped = base_frames(helix)
    rows, frames = [], []
    for k, p in enumerate(helix.pairs, 1):
        pars, mst, morg = bpstep_par(RII[k - 1], OII[k - 1], RI[k - 1], OI[k - 1])
        frames.append((mst, morg))
        rows.append([k, f"{p.i.base}{'+' if not p.antiparallel else '-'}{p.j.base}", *pars])
    df = pd.DataFrame(rows, columns=["bp", "pair"] + BP_COLS)
    df.attrs["frames_flipped"] = flipped
    df.attrs["wc_info"] = wc
    return df, frames


def step_parameters(helix, frames):
    rows = []
    for k in range(helix.nbp - 1):
        (r1, o1), (r2, o2) = frames[k], frames[k + 1]
        pars, _, _ = bpstep_par(r1, o1, r2, o2)
        p, q = helix.pairs[k], helix.pairs[k + 1]
        rows.append([k + 1, f"{p.i.base}{q.i.base}/{q.j.base}{p.j.base}", *pars])
    return pd.DataFrame(rows, columns=["step", "name"] + STEP_COLS)


def _gw_angle(xyz, idx, pvec12):
    p1 = unit(xyz[idx[1]] - xyz[idx[0]])
    p2 = unit(xyz[idx[3]] - xyz[idx[2]])
    return angle_deg(p1 + p2, pvec12)


def groove_widths(helix):
    """Exact port of 3DNA groove_width (antiparallel duplex).
    Values are raw P-P distances (subtract 5.8 A for phosphate vdW radii)."""
    nbp = helix.nbp
    # 1-based phosphate tables: phos[1][i] strand I nt at level i; phos[2][i] strand II nt
    phos = {1: [None] + [p.i.atoms.get("P") for p in helix.pairs],
            2: [None] + [p.j.atoms.get("P") for p in helix.pairs]}
    nbpm1 = nbp - 1
    gw = np.full((nbpm1 + 1, 5), np.nan)

    def P(s, i):
        return phos[s][i] if 1 <= i <= nbp else None

    iminor = [None, 1, -2, 2, -1]
    imajor = [None, -2, 2]
    for i in range(1, nbpm1 + 1):
        idx = [None] + [i + iminor[j] for j in range(1, 5)]
        if all(1 <= idx[j] <= nbpm1 for j in range(1, 5)):
            pp = [None, P(1, idx[1] + 1), P(2, idx[2]), P(1, idx[3] + 1), P(2, idx[4])]
            if all(x is not None for x in pp[1:]):
                va, vb = pp[1] - pp[2], pp[3] - pp[4]
                dpa, dpb = np.linalg.norm(va), np.linalg.norm(vb)
                gw[i, 1] = 0.5 * (dpa + dpb)
                m1 = [idx[k] - 1 for k in range(1, 5)]
                p1 = [idx[k] + 1 for k in range(1, 5)]
                if all(x >= 1 for x in m1) and all(x <= nbpm1 for x in p1):
                    ppa = [P(1, p1[0] + 1), P(1, m1[0] + 1), P(2, p1[1]), P(2, m1[1])]
                    ppb = [P(1, p1[2] + 1), P(1, m1[2] + 1), P(2, p1[3]), P(2, m1[3])]
                    if all(x is not None for x in ppa + ppb):
                        anga = np.radians(_gw_angle(ppa, [0, 1, 2, 3], va))
                        angb = np.radians(_gw_angle(ppb, [0, 1, 2, 3], vb))
                        gw[i, 2] = 0.5 * (dpa * np.sin(anga) + dpb * np.sin(angb))
        idx = [None] + [i + imajor[j] for j in range(1, 3)]
        if all(1 <= idx[j] <= nbpm1 for j in range(1, 3)):
            pp1, pp2 = P(1, idx[1] + 1), P(2, idx[2])
            if pp1 is not None and pp2 is not None:
                va = pp1 - pp2
                dpa = np.linalg.norm(va)
                gw[i, 3] = dpa
                m1 = [idx[k] - 1 for k in (1, 2)]
                p1 = [idx[k] + 1 for k in (1, 2)]
                if all(x >= 1 for x in m1) and all(x <= nbpm1 for x in p1):
                    ppa = [P(1, p1[0] + 1), P(1, m1[0] + 1), P(2, p1[1]), P(2, m1[1])]
                    if all(x is not None for x in ppa):
                        anga = np.radians(_gw_angle(ppa, [0, 1, 2, 3], va))
                        gw[i, 4] = dpa * np.sin(anga)
    rows = []
    for i in range(1, nbpm1 + 1):
        p, q = helix.pairs[i - 1], helix.pairs[i]
        rows.append([i, f"{p.i.base}{q.i.base}/{q.j.base}{p.j.base}", *gw[i, 1:5]])
    return pd.DataFrame(rows, columns=["step", "name", "minor_PP", "minor_refined",
                                       "major_PP", "major_refined"])


def analyze(helix):
    bp, frames = base_pair_frames(helix)
    return {"bp": bp, "step": step_parameters(helix, frames),
            "helical": helical_parameters(helix, frames),
            "groove": groove_widths(helix), "frames": frames}
