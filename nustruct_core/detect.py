"""Automatic detection of base pairs and double-helical segments.

Pair criteria follow the defaults reported by 3DNA find_pair
(origin distance <= 15 A, vertical separation <= 2.5 A, angle between base
normals <= 65 deg, N1/N9 distance >= 4.5 A, at least one base-base N/O
contact <= 4.0 A), with the 3DNA-style score d + 2*dv + angle/20 (minus a bonus of 2.0 for
complementary, antiparallel A-T/A-U/G-C partners, so that distorted
Watson-Crick pairs are not lost to competing contacts).
Helices are assembled from covalent O3'-P connectivity: two pairs (i, j) and
(k, l) are consecutive when k follows i and j follows l in sequence.
"""
from dataclasses import dataclass, field
import numpy as np

from .geometry import angle_deg, unit
from .structure import read_structure, nucleotides, WC_PAIRS

BASE_ATOMS_EXCL = {"C1'", "C2'", "C3'", "C4'", "O4'", "O3'", "O5'", "C5'", "P",
                   "OP1", "OP2", "O1P", "O2P", "O2'", "OP3", "O3P"}

CRIT = dict(max_dorg=15.0, max_dv=2.5, max_plane=65.0, min_dNN=4.5,
            max_hb=4.0, max_O3P=2.5, helix_break=7.8)


@dataclass
class BasePair:
    i: object                # Residue on strand I
    j: object                # Residue on strand II
    score: float
    dorg: float
    dv: float
    plane: float
    antiparallel: bool

    @property
    def name(self):
        return f"{self.i.base}-{self.j.base}"

    @property
    def is_wc(self):
        return self.antiparallel and (self.i.base + self.j.base) in WC_PAIRS


@dataclass
class Helix:
    pairs: list = field(default_factory=list)
    breaks: list = field(default_factory=list)   # level indices after which the backbone is broken

    @property
    def nbp(self):
        return len(self.pairs)

    @property
    def parallel(self):
        return not all(p.antiparallel for p in self.pairs)

    def layout(self):
        """Curves+ layout: strand I runs 5'->3' with level; strand II is
        antiparallel (idr -1), or parallel (idr +1) for parallel duplexes."""
        from .curves import Layout
        return Layout([[p.i for p in self.pairs], [p.j for p in self.pairs]],
                      [1, 1] if self.parallel else [1, -1])

    @property
    def strand1(self):
        return [p.i for p in self.pairs]

    @property
    def strand2(self):
        return [p.j for p in self.pairs]

    @property
    def seq1(self):
        return "".join(p.i.base for p in self.pairs)

    @property
    def seq2(self):
        return "".join(p.j.base for p in self.pairs)

    @property
    def is_rna(self):
        return all(r.is_rna for p in self.pairs for r in (p.i, p.j))

    @property
    def kind(self):
        """'DNA', 'RNA' or 'DNA/RNA hybrid' (by the presence of 2'-OH groups)."""
        flags = [r.is_rna for p in self.pairs for r in (p.i, p.j)]
        return "RNA" if all(flags) else ("DNA" if not any(flags) else "DNA/RNA hybrid")

    @property
    def frac_wc(self):
        return np.mean([p.is_wc for p in self.pairs]) if self.pairs else 0.0

    def describe(self):
        s1, s2 = self.pairs[0], self.pairs[-1]
        kind = self.kind + (" parallel" if self.parallel else "")
        return (f"{kind} duplex, {self.nbp} bp | strand I {s1.i.label} -> {s2.i.label} "
                f"5'-{self.seq1}-3' | strand II {s1.j.label} -> {s2.j.label} "
                f"3'-{self.seq2}-5' | WC fraction {self.frac_wc:.2f}"
                + (f" | breaks after levels {self.breaks}" if self.breaks else ""))


def _base_polar(res):
    return [(n, x) for n, x in res.atoms.items()
            if n not in BASE_ATOMS_EXCL and n[0] in "NO"]


def _pair_check(a, b, crit):
    d = b.o - a.o
    dorg = np.linalg.norm(d)
    if dorg > crit["max_dorg"]:
        return None
    za, zb = a.R[:, 2], b.R[:, 2]
    anti = np.dot(za, zb) < 0
    zm = unit(za - zb) if anti else unit(za + zb)
    dv = abs(np.dot(d, zm))
    plane = angle_deg(za, -zb if anti else zb)
    if dv > crit["max_dv"] or plane > crit["max_plane"]:
        return None
    na = a.atoms["N9" if a.is_purine else "N1"]
    nb = b.atoms["N9" if b.is_purine else "N1"]
    if np.linalg.norm(na - nb) < crit["min_dNN"]:
        return None
    pa, pb = _base_polar(a), _base_polar(b)
    if not pa or not pb:
        return None
    A = np.array([x for _, x in pa])
    B = np.array([x for _, x in pb])
    dmin = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min()
    if dmin > crit["max_hb"]:
        return None
    score = dorg + 2 * dv + plane / 20.0
    if anti and (a.base + b.base) in WC_PAIRS:
        score -= crit.get("wc_bonus", 2.0)     # favour complementary partners
    return score, dorg, dv, plane, anti


def find_pairs(nts, crit=CRIT, only=None):
    """Mutual-best base pairing (one partner per base), applied iteratively:
    after each round the paired bases are removed and the remaining bases are
    matched again, so that a base whose best partner is already paired can
    still pair with its next best candidate."""
    n = len(nts)
    cand = {}
    O = np.array([r.o for r in nts])
    succ, _ = connectivity(nts, crit)
    linked = {(id(a), id(b)) for a in nts for b in [succ.get(id(a))] if b is not None}
    for ia in range(n):
        dists = np.linalg.norm(O - O[ia], axis=1)
        for ib in np.where(dists <= crit["max_dorg"])[0]:
            if ib <= ia:
                continue
            # covalently linked neighbours (stacked in the same strand) cannot pair
            if (id(nts[ia]), id(nts[ib])) in linked or (id(nts[ib]), id(nts[ia])) in linked:
                continue
            res = _pair_check(nts[ia], nts[ib], crit)
            if res is not None and (only is None or bool(res[4]) == only):
                cand[(ia, ib)] = res
    taken, pairs = set(), []
    while True:
        best = {}
        for (ia, ib), res in cand.items():
            if ia in taken or ib in taken:
                continue
            for x, y in ((ia, ib), (ib, ia)):
                if x not in best or res[0] < best[x][0]:
                    best[x] = (res[0], y)
        new = [(ia, ib) for (ia, ib) in cand
               if ia not in taken and ib not in taken
               and best[ia][1] == ib and best[ib][1] == ia]
        if not new:
            break
        for ia, ib in new:
            taken.update((ia, ib))
            pairs.append(BasePair(nts[ia], nts[ib], *cand[(ia, ib)]))
    return pairs


def connectivity(nts, crit=CRIT):
    """5'->3' successor map from O3'(i)-P(j) distances."""
    succ, pred = {}, {}
    P = [(k, r.atoms["P"]) for k, r in enumerate(nts) if "P" in r.atoms]
    if not P:
        return succ, pred
    pidx = np.array([k for k, _ in P])
    pxyz = np.array([x for _, x in P])
    for k, r in enumerate(nts):
        o3 = r.atoms.get("O3'")
        if o3 is None:
            continue
        d = np.linalg.norm(pxyz - o3, axis=1)
        m = int(np.argmin(d))
        if d[m] <= crit["max_O3P"] and pidx[m] != k:
            succ[id(r)] = nts[pidx[m]]
            pred[id(nts[pidx[m]])] = r
    return succ, pred


def assemble_helices(nts, pairs, crit=CRIT, min_bp=4, allow_stack_gaps=True, parallel=True):
    succ, pred = connectivity(nts, crit)
    out = []
    for anti in ((True, False) if parallel else (True,)):
        out += _assemble(nts, pairs, succ, pred, crit, min_bp, allow_stack_gaps, anti)
    out.sort(key=lambda h: h.pairs[0].i.order)
    return out


def _assemble(nts, pairs, succ, pred, crit, min_bp, allow_stack_gaps, anti):
    partner = {}
    for p in pairs:
        if p.antiparallel == anti:
            partner[id(p.i)] = (p, p.i, p.j)
            partner[id(p.j)] = (p, p.j, p.i)

    def nxt(a, b):
        """pair following (a,b) with a on strand I running 5'->3'."""
        sa = succ.get(id(a))
        pb = pred.get(id(b)) if anti else succ.get(id(b))
        if sa is not None and pb is not None and id(sa) in partner and partner[id(sa)][2] is pb:
            return sa, pb, False
        return None

    def prv(a, b):
        pa = pred.get(id(a))
        sb = succ.get(id(b)) if anti else pred.get(id(b))
        if pa is not None and sb is not None and id(pa) in partner and partner[id(pa)][2] is sb:
            return pa, sb
        return None

    def stack_next(a, b, used):
        """geometric continuation across a missing backbone link (antiparallel only)."""
        best = None
        oab = (a.o + b.o) / 2
        for p in pairs:
            if not p.antiparallel or id(p) in used:
                continue
            for c, d_ in ((p.i, p.j), (p.j, p.i)):
                ocd = (c.o + d_.o) / 2
                dist = np.linalg.norm(ocd - oab)
                if dist > crit["helix_break"] or dist < 2.0:
                    continue
                if np.dot(c.R[:, 2], a.R[:, 2]) < 0.5 or np.dot(d_.R[:, 2], b.R[:, 2]) < 0.5:
                    continue
                if np.dot(c.o - a.o, a.R[:, 2]) <= 0:
                    continue
                if best is None or dist < best[0]:
                    best = (dist, c, d_, p)
        return best

    used, helices = set(), []
    for p0 in pairs:
        if p0.antiparallel != anti or id(p0) in used:
            continue
        a, b = p0.i, p0.j
        guard = 0
        while guard < 100000:
            step = prv(a, b)
            if step is not None and id(partner[id(step[0])][0]) not in used:
                a, b = step
                guard += 1
            else:
                break
        hel = Helix()
        while True:
            pr = partner[id(a)][0]
            if id(pr) in used:
                break
            used.add(id(pr))
            hel.pairs.append(BasePair(a, b, pr.score, pr.dorg, pr.dv, pr.plane, anti))
            step = nxt(a, b)
            if step is None and allow_stack_gaps and anti:
                st = stack_next(a, b, used)
                if st is not None:
                    hel.breaks.append(len(hel.pairs))
                    a, b = st[1], st[2]
                    continue
            if step is None:
                break
            a, b = step[0], step[1]
        helices.append(hel)
    return [_orient(h) for h in helices if h.nbp >= min_bp]


def _orient(h):
    """Choose strand I as the strand whose 5' end appears first in the file."""
    anti = h.pairs[0].antiparallel
    n = h.nbp
    if anti:
        if h.pairs[-1].j.order < h.pairs[0].i.order:
            new = Helix()
            new.pairs = [BasePair(p.j, p.i, p.score, p.dorg, p.dv, p.plane, True) for p in reversed(h.pairs)]
            new.breaks = [n - k for k in reversed(h.breaks)]
            return new
        return h
    if h.pairs[0].j.order < h.pairs[0].i.order:
        new = Helix()
        new.pairs = [BasePair(p.j, p.i, p.score, p.dorg, p.dv, p.plane, False) for p in h.pairs]
        new.breaks = list(h.breaks)
        return new
    return h


def detect(path, model=1, min_bp=4, dna_only=True, crit=CRIT, parallel_pass=True):
    """Read a PDB file and return (nucleotides, pairs, helices).

    A second pass pairs the bases again with parallel contacts only, so that the
    parallel strands of a triplex (a base already in a Watson-Crick pair can
    also form a Hoogsteen-type pair) give a parallel duplex."""
    residues = read_structure(path, model=model)
    nts = nucleotides(residues)
    # contacts inside a 4-base multiplet (G-/I-quartet) are not duplex pairs
    from .multiplex import multiplets
    quartets = [set(id(r) for r in c) for c in multiplets(nts) if len(c) == 4]

    def in_quartet(p):
        return not p.antiparallel and any(id(p.i) in q and id(p.j) in q for q in quartets)
    pairs = [p for p in find_pairs(nts, crit) if not in_quartet(p)]
    hel = assemble_helices(nts, pairs, crit, min_bp=min_bp)
    if parallel_pass:
        par = [p for p in find_pairs(nts, crit, only=False) if not in_quartet(p)]
        have = {frozenset((id(p.i), id(p.j))) for p in pairs}
        extra = [p for p in par if frozenset((id(p.i), id(p.j))) not in have]
        if extra:
            succ, pred = connectivity(nts, crit)
            more = _assemble(nts, par, succ, pred, crit, min_bp, False, False)
            keyset = {tuple(sorted(id(r) for p in h.pairs for r in (p.i, p.j))) for h in hel}
            for h in more:
                k = tuple(sorted(id(r) for p in h.pairs for r in (p.i, p.j)))
                if k not in keyset:
                    hel.append(h)
            hel.sort(key=lambda h: h.pairs[0].i.order)
            # keep second-pass (parallel) pairs only where they form a parallel duplex
            inpar = {frozenset((id(p.i), id(p.j))) for h in hel if h.parallel for p in h.pairs}
            pairs = pairs + [p for p in extra if frozenset((id(p.i), id(p.j))) in inpar]
    if dna_only:
        hel = [h for h in hel if not h.is_rna]
    return nts, pairs, hel
