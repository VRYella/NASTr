"""Detection of multi-stranded helices (base triples, G-/I-quadruplexes).

A multiplet is a connected set of 3 or 4 coplanar bases linked by base-base
hydrogen-bond contacts (N/O...N/O <= 3.5 A, vertical separation <= 2.0 A,
origin distance <= 12 A). Consecutive multiplets are stacked when every base
of one is covalently linked (O3'-P) to a distinct base of the other. The
resulting strands are ordered cyclically around the stacking direction, the
first strand running 5'->3' with increasing level (Curves+ convention).
"""
from dataclasses import dataclass, field
import numpy as np

from .geometry import angle_deg, unit
from .detect import CRIT, BASE_ATOMS_EXCL, connectivity, _base_polar

MX = dict(max_dorg=12.0, max_dv=2.0, max_plane=45.0, max_hb=3.5)


@dataclass
class Multiplex:
    levels: list                        # levels[m][k] -> Residue
    idr: list
    breaks: list = field(default_factory=list)

    @property
    def nst(self):
        return len(self.idr)

    @property
    def nlev(self):
        return len(self.levels)

    def layout(self):
        from .curves import Layout
        strands = [[lv[k] for lv in self.levels] for k in range(self.nst)]
        return Layout(strands, self.idr)

    @property
    def is_rna(self):
        return all(r.is_rna for lv in self.levels for r in lv)

    @property
    def kind(self):
        flags = [r.is_rna for lv in self.levels for r in lv]
        return "RNA" if all(flags) else ("DNA" if not any(flags) else "DNA/RNA hybrid")

    def describe(self):
        kind = {3: "triplex", 4: "quadruplex"}.get(self.nst, f"{self.nst}-stranded")
        seq = " | ".join("".join(lv[k].base for lv in self.levels) for k in range(self.nst))
        dirs = "".join("+" if d > 0 else "-" for d in self.idr)
        s1, sn = self.levels[0][0], self.levels[-1][0]
        return (f"{self.kind} {kind}, {self.nlev} levels x {self.nst} strands "
                f"(directions {dirs}) | strand 1 {s1.label} -> {sn.label} | {seq}")


def _edge(a, b, mx=MX):
    d = b.o - a.o
    dorg = np.linalg.norm(d)
    if dorg > mx["max_dorg"]:
        return False
    za, zb = a.R[:, 2], b.R[:, 2]
    zb2 = zb if np.dot(za, zb) > 0 else -zb
    zm = unit(za + zb2)
    if abs(np.dot(d, zm)) > mx["max_dv"] or angle_deg(za, zb2) > mx["max_plane"]:
        return False
    pa, pb = _base_polar(a), _base_polar(b)
    if not pa or not pb:
        return False
    A, B = np.array([x for _, x in pa]), np.array([x for _, x in pb])
    return np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min() <= mx["max_hb"]


def _refine(comp, adj):
    """A component with more than 4 bases (e.g. a loop base touching a tetrad) is
    reduced to the best 3- or 4-membered cycle-like subset: every member must
    contact at least two others, and the most coplanar subset (smallest spread
    of the base origins along the mean normal) is kept."""
    from itertools import combinations
    best = None
    for size in (4, 3):
        for sub in combinations(comp, size):
            S = set(sub)
            if any(len(adj[i] & S) < 2 for i in sub):
                continue
            z = np.mean([nts_z[i] for i in sub], axis=0) if False else None
            best = best or []
            best.append(sub)
        if best:
            return list(best[0]) if len(best) == 1 else list(min(best, key=lambda s: _spread(s)))
    return None


_ORIG = {}


def _spread(sub):
    pts = np.array([_ORIG[i][0] for i in sub])
    zs = np.array([_ORIG[i][1] for i in sub])
    zm = unit(zs.mean(0))
    return float(np.ptp(pts @ zm))


def multiplets(nts, mx=None):
    mx = {**MX, **(mx or {})}
    n = len(nts)
    O = np.array([r.o for r in nts])
    _ORIG.clear()
    _ORIG.update({i: (nts[i].o, nts[i].R[:, 2] * (1 if nts[i].R[:, 2] @ nts[0].R[:, 2] > 0 else -1))
                  for i in range(n)})
    adj = {i: set() for i in range(n)}
    for i in range(n):
        near = np.where(np.linalg.norm(O - O[i], axis=1) <= mx["max_dorg"])[0]
        for j in near:
            if j > i and _edge(nts[i], nts[j], mx):
                adj[i].add(j)
                adj[j].add(i)
    seen, comps = set(), []
    for i in range(n):
        if i in seen or not adj[i]:
            continue
        stack, comp = [i], []
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack.extend(adj[x] - seen)
        comp = sorted(comp)
        if len(comp) > 4:
            sub = _refine(comp, adj)
            if sub is None:
                continue
            comp = sorted(sub)
        comps.append(comp)
    return [[nts[i] for i in c] for c in comps]


def find_multiplexes(nts, min_levels=3, crit=CRIT, thresholds=None):
    """Triplexes / quadruplexes. ``thresholds`` overrides the contact criteria
    (max_dorg, max_dv, max_plane, max_hb); see diagnose()."""
    succ, pred = connectivity(nts, crit)
    comps = [c for c in multiplets(nts, thresholds) if len(c) in (3, 4)]
    owner = {id(r): ci for ci, c in enumerate(comps) for r in c}
    # links between multiplets: (ci, cj) -> {id(base_i): (base_j, +1/-1)}
    links = {}
    for ci, c in enumerate(comps):
        for r in c:
            for typ, nb in ((1, succ.get(id(r))), (-1, pred.get(id(r)))):
                if nb is not None and id(nb) in owner and owner[id(nb)] != ci \
                        and len(comps[owner[id(nb)]]) == len(c):
                    links.setdefault((ci, owner[id(nb)]), {})[id(r)] = (nb, typ)
    nbrs = {}
    for (ci, cj), m in links.items():
        if len(m) == len(comps[ci]) and len({id(v[0]) for v in m.values()}) == len(m):
            nbrs.setdefault(ci, set()).add(cj)
    seen, chains = set(), []
    for ci in sorted(nbrs, key=lambda x: min(r.order for r in comps[x])):
        if ci in seen or len(nbrs[ci]) != 1:
            continue
        chain, cur, prev = [ci], ci, None
        while True:
            nxt = [x for x in nbrs.get(cur, ()) if x != prev and x not in chain]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            chain.append(cur)
        seen.update(chain)
        if len(chain) >= min_levels:
            chains.append(chain)
    out = []
    for chain in chains:
        mx = _build(comps, links, chain)
        if mx is not None:
            out.append(mx)
    return out


def _build(comps, links, chain):
    first, second = comps[chain[0]], comps[chain[1]]
    lk = links[(chain[0], chain[1])]
    # strand 1: a base running 5'->3' upwards (link type +1), earliest in file
    fwd = [r for r in first if lk[id(r)][1] > 0]
    if not fwd:                        # chain runs against strand direction: reverse it
        chain = chain[::-1]
        first, second = comps[chain[0]], comps[chain[1]]
        lk = links[(chain[0], chain[1])]
        fwd = [r for r in first if lk[id(r)][1] > 0]
        if not fwd:
            return None
    s1 = min(fwd, key=lambda r: r.order)
    axis = unit(np.mean([r.o for r in second], axis=0) - np.mean([r.o for r in first], axis=0))
    cen = np.mean([r.o for r in first], axis=0)
    e1 = unit(s1.o - cen - np.dot(s1.o - cen, axis) * axis)
    e2 = np.cross(axis, e1)

    def angle(r):
        v = r.o - cen
        return np.degrees(np.arctan2(np.dot(v, e2), np.dot(v, e1))) % 360.0
    ordered = sorted(first, key=angle)
    k0 = [id(r) for r in ordered].index(id(s1))
    ordered = ordered[k0:] + ordered[:k0]
    levels = [ordered]
    idr = [lk[id(r)][1] for r in ordered]
    cur = ordered
    for ci, cj in zip(chain[:-1], chain[1:]):
        m = links[(ci, cj)]
        cur = [m[id(r)][0] for r in cur]
        levels.append(cur)
    return Multiplex(levels, idr)


def diagnose(nts, crit=CRIT, thresholds=None):
    """Explain what the multiplex search sees: multiplet sizes found, how many
    pairs of multiplets are covalently linked, and which chains were built.
    Use it to tune ``thresholds`` when a triplex/quadruplex is not detected."""
    import pandas as pd
    succ, pred = connectivity(nts, crit)
    allc = multiplets(nts, thresholds)
    comps = [c for c in allc if len(c) in (3, 4)]
    owner = {id(r): ci for ci, c in enumerate(comps) for r in c}
    linked = {}
    for ci, c in enumerate(comps):
        for r in c:
            for nb in (succ.get(id(r)), pred.get(id(r))):
                if nb is not None and id(nb) in owner and owner[id(nb)] != ci:
                    linked[(ci, owner[id(nb)])] = linked.get((ci, owner[id(nb)]), 0) + 1
    full = sum(1 for (a, b), n in linked.items() if n >= len(comps[a]) and a < b)
    rows = [dict(item="covalent O3'-P links found (O3' and P atoms present)", value=len(succ)),
            dict(item="connected contact groups (2 bases = pairs excluded)", value=len(allc)),
            dict(item="3-base multiplets", value=sum(1 for c in allc if len(c) == 3)),
            dict(item="4-base multiplets", value=sum(1 for c in allc if len(c) == 4)),
            dict(item="multiplet pairs linked by >= n covalent links (stackable)", value=full),
            dict(item="stacked multiplexes built", value=len(find_multiplexes(nts, crit=crit, thresholds=thresholds)))]
    out = pd.DataFrame(rows)
    hints = []
    if len(succ) == 0:
        hints.append("No O3'-P links: backbone atoms missing, so strands cannot be followed.")
    if not any(len(c) in (3, 4) for c in allc):
        hints.append("No 3/4-base multiplets: try larger thresholds, e.g. thresholds=dict(max_hb=4.0, max_dv=2.5, max_plane=60).")
    elif full == 0:
        hints.append("Multiplets exist but none are linked: check chain breaks / missing P or O3' atoms between levels.")
    return out, hints
