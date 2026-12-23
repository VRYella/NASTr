"""Optional: run the original programs (3DNA v2.4, NUPARM, Curves+) when
they are installed, and parse their outputs, so that the Python
re-implementations can be checked against the native results.

Each detected helix is written to a clean PDB file (strand I as chain A,
residues 1..n; strand II as chain B, residues n+1..2n, both 5'->3'), so that
all three programs see exactly the same duplex.
Paths are taken from arguments or the environment variables X3DNA (3DNA
root folder), NUPARM_EXE, CURVES_EXE and CURVES_LIB (library prefix as given to Curves+,
e.g. /path/to/curves/standard for standard_b.lib, standard_s.lib, ...).
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import pandas as pd

BB_ORDER = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]


def write_helix_pdb(helix, path):
    """Write the helix as a two-chain PDB with canonical residue names."""
    lines, serial = [], 1
    n = helix.nbp
    strands = [("A", [p.i for p in helix.pairs], 1),
               ("B", [p.j for p in reversed(helix.pairs)], n + 1)]
    for chain, residues, start in strands:
        for k, res in enumerate(residues):
            rname = ("D" if not res.is_rna else "") + res.base
            names = [a for a in BB_ORDER if a in res.atoms] + \
                    [a for a in res.atoms if a not in BB_ORDER]
            for a in names:
                x, y, z = res.atoms[a]
                aname = a.replace("OP1", "OP1").ljust(3)
                aname = (" " + aname) if len(a) < 4 else a
                lines.append(f"ATOM  {serial:5d} {aname:<4s} {rname:>3s} {chain}{start + k:4d}    "
                             f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {a[0]}")
                serial += 1
        lines.append("TER")
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")
    return path


def _run(cmd, cwd, stdin=None, env=None):
    return subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True, text=True,
                          shell=isinstance(cmd, str), env=env, timeout=600)


# --------------------------------------------------------------------------- 3DNA
def run_3dna(helix, x3dna_root=None, workdir=None):
    root = x3dna_root or os.environ.get("X3DNA")
    if not root or not Path(root, "bin", "analyze").exists():
        return None
    wd = Path(workdir or tempfile.mkdtemp(prefix="dnageom_3dna_"))
    wd.mkdir(parents=True, exist_ok=True)
    write_helix_pdb(helix, wd / "helix.pdb")
    env = dict(os.environ, X3DNA=str(root))
    _run([str(Path(root, "bin", "find_pair")), "helix.pdb", "helix.inp"], wd, env=env)
    _run([str(Path(root, "bin", "analyze")), "helix.inp"], wd, env=env)
    out = wd / "helix.out"
    return parse_3dna_out(out) if out.exists() else None


def parse_3dna_out(path):
    txt = Path(path).read_text().splitlines()

    def block(title, ncol, start_key):
        for k, line in enumerate(txt):
            if line.strip().startswith(title):
                rows = []
                for l2 in txt[k + 2:]:
                    if "~~~~" in l2 or not l2.strip():
                        break
                    parts = l2.split()
                    vals = [None if v == "----" else float(v) for v in parts[-ncol:]]
                    rows.append([int(parts[0]), parts[1]] + vals)
                return rows
        return []
    bp = pd.DataFrame(block("Local base-pair parameters", 6, "bp"),
                      columns=["bp", "pair", "Shear", "Stretch", "Stagger", "Buckle", "Propeller", "Opening"])
    st = pd.DataFrame(block("Local base-pair step parameters", 6, "step"),
                      columns=["step", "name", "Shift", "Slide", "Rise", "Tilt", "Roll", "Twist"])
    hel = pd.DataFrame(block("Local base-pair helical parameters", 6, "step"),
                       columns=["step", "name", "X-disp", "Y-disp", "h-Rise", "Incl", "Tip", "h-Twist"])
    gro = []
    for k, line in enumerate(txt):
        if "P-P     Refined     P-P     Refined" in line:
            for l2 in txt[k + 1:]:
                parts = l2.split()
                if len(parts) != 6 or not parts[0].isdigit():
                    break
                gro.append([int(parts[0]), parts[1]] +
                           [float("nan") if v == "---" else float(v) for v in parts[2:]])
            break
    gr = pd.DataFrame(gro, columns=["step", "name", "minor_PP", "minor_refined", "major_PP", "major_refined"])
    return {"bp": bp, "step": st, "helical": hel, "groove": gr}


# --------------------------------------------------------------------------- NUPARM
def run_nuparm(helix, exe=None, workdir=None, orient="O"):
    exe = exe or os.environ.get("NUPARM_EXE") or shutil.which("nuparm")
    if not exe or not Path(exe).exists():
        return None
    wd = Path(workdir or tempfile.mkdtemp(prefix="dnageom_nuparm_"))
    wd.mkdir(parents=True, exist_ok=True)
    write_helix_pdb(helix, wd / "helix.pdb")
    def _find():
        return next(iter(list(wd.glob("helix.prm")) + list(wd.glob("helix.PRM"))), None)
    _run([str(exe), "helix.pdb"] + (["-orient", orient] if orient else []), wd)
    out = _find()
    if out is None and orient:
        # NUPARM's own LINEFIT can crash for some helices: repeat without re-orientation
        # (the global parameters are then not available from the native program)
        _run([str(exe), "helix.pdb"], wd)
        out = _find()
    return parse_nuparm_prm(out) if out else None


def _fw(line, start, n, width=8):
    out = []
    for k in range(n):
        txt = line[start + k * width: start + (k + 1) * width].strip()
        try:
            out.append(float(txt))
        except ValueError:
            out.append(float("nan"))
    return out


def parse_nuparm_prm(path):
    """Parse LC (step), HL (local helical), BP (intra), BL (base-centred) and GL (global) lines."""
    st, hl, bp, bl, gl = [], [], [], [], []
    for line in Path(path).read_text().splitlines():
        tag = line[:2]
        if tag not in ("LC", "HL", "BP", "BL", "GL") or len(line) < 22:
            continue
        m = re.match(r"^\w\w\s+(\d+)\s+(\S+)\s+(\d+)", line)
        if not m:
            continue
        idx, name, start = int(m.group(1)), m.group(2), m.end()
        if tag == "LC":
            st.append([idx, name] + _fw(line, start, 7))
        elif tag == "HL":
            hl.append([idx, name] + _fw(line, start, 6))
        elif tag == "BP":
            bp.append([idx, name] + _fw(line, start, 7))
        elif tag == "BL":
            bl.append([idx, name] + _fw(line, start, 6))
        elif tag == "GL":
            gl.append([idx, name] + _fw(line, start, 6))
    out = {"step": pd.DataFrame(st, columns=["step", "name", "Tilt", "Roll", "Twist", "Shift", "Slide", "Rise", "Cup"]),
           "helical": pd.DataFrame(hl, columns=["step", "name", "Inclination", "Tip", "H-Twist", "dx", "dy", "dz"]),
           "bp": pd.DataFrame(bp, columns=["bp", "pair", "Propeller", "Buckle", "OpenAn", "Lambda1", "Lambda2",
                                           "C1'-C1'", "C8-C6"]),
           "bl": pd.DataFrame(bl, columns=["bp", "pair", "Buckle", "Open", "Propel", "Stagger", "Shear", "Stretch"])}
    if gl and "NOT been reoriented" not in Path(path).read_text():
        out["global"] = pd.DataFrame(gl, columns=["bp", "pair", "Inclin", "Tip", "Twist", "dx", "dy", "dz"])
    return out


# --------------------------------------------------------------------------- Curves+
def write_layout_pdb(lay, path):
    """Write a Curves+ layout: residues numbered strand after strand, level order."""
    lines, serial, num = [], 1, 0
    numbers = []
    for k in range(lay.nst):
        nk = []
        for m in range(lay.nlev):
            res = lay.res(k, m)
            if res is None:
                nk.append(0)
                continue
            num += 1
            nk.append(num)
            rname = ("D" if not res.is_rna else "") + res.base
            names = [a for a in BB_ORDER if a in res.atoms] + [a for a in res.atoms if a not in BB_ORDER]
            for a in names:
                x, y, z = res.atoms[a]
                aname = (" " + a.ljust(3)) if len(a) < 4 else a
                lines.append(f"ATOM  {serial:5d} {aname:<4s} {rname:>3s} {'ABCD'[k]}{num:4d}    "
                             f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {a[0]}")
                serial += 1
        lines.append("TER")
        numbers.append(nk)
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")
    return numbers


def _range_text(nums):
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[i] > 0 and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}:{nums[j]}" if j - i >= 2 else " ".join(str(x) for x in nums[i:j + 1]))
        i = j + 1
    return " ".join(out)


def run_curves(obj, exe=None, lib=None, workdir=None):
    from .curves import as_layout
    exe = exe or os.environ.get("CURVES_EXE") or shutil.which("Cur+")
    lib = lib or os.environ.get("CURVES_LIB")
    if not exe or not Path(exe).exists() or not lib:
        return None
    lay = as_layout(obj)
    wd = Path(workdir or tempfile.mkdtemp(prefix="dnageom_curves_"))
    wd.mkdir(parents=True, exist_ok=True)
    numbers = write_layout_pdb(lay, wd / "helix.pdb")
    idr = (lay.idr + [0, 0, 0, 0])[:4]
    stdin = (f"&inp file=helix.pdb, lis=helix, lib={lib}, &end\n"
             f"{lay.nst} {' '.join(str(x) for x in idr)}\n"
             + "\n".join(_range_text(nk) for nk in numbers) + "\n")
    _run([str(exe)], wd, stdin=stdin)
    out = wd / "helix.lis"
    return parse_curves_lis(out) if out.exists() else None


def _num(tok):
    try:
        return float(tok)
    except ValueError:
        return float("nan")


def parse_curves_lis(path):
    txt = Path(path).read_text().splitlines()
    numrow = re.compile(r"^\s*(\d+)\)")

    def rows_after(tag):
        rows, on = [], False
        for line in txt:
            s = line.strip()
            if s.startswith(tag):
                on = True
                continue
            if on and s.startswith("(") and not s.startswith(tag):
                break
            if on and numrow.match(line):
                rows.append(line)
        return rows
    # (A) axis
    ax = []
    for line in rows_after("(A)"):
        t = line.split()
        ax.append([int(t[0].rstrip(")"))] + [_num(v) for v in t[-5:]])
    axis = pd.DataFrame(ax, columns=["level", "Xdisp", "Ydisp", "Inclin", "Tip", "Ax-bend"])
    # (B) intra (blocks per strand pair are concatenated; first block = strands 1-2)
    bp = []
    seen = set()
    for line in rows_after("(B)"):
        t = line.split()
        idx = int(t[0].rstrip(")"))
        if idx in seen:
            break
        seen.add(idx)
        bp.append([idx] + [_num(v) for v in t[-6:]])
    bp = pd.DataFrame(bp, columns=["bp", "Shear", "Stretch", "Stagger", "Buckle", "Propeller", "Opening"])
    # (C) inter
    st = []
    for line in rows_after("(C)"):
        t = line.split()
        st.append([int(t[0].rstrip(")"))] + [_num(v) for v in t[-8:]])
    step = pd.DataFrame(st, columns=["step", "Shift", "Slide", "Rise", "Tilt", "Roll", "Twist", "H-Ris", "H-Twi"])
    # (D) backbone
    bb, cur = {}, None
    on = False
    for line in txt:
        s = line.strip()
        if s.startswith("(D)"):
            on = True
            continue
        if on and s.startswith("(E)"):
            break
        if not on:
            continue
        m = re.match(r"^\s*Strand\s+(\d)", line)
        if m:
            cur = int(m.group(1))
            bb[cur] = []
            continue
        if cur and numrow.match(line):
            t = line.split()
            vals = t[-10:]
            bb[cur].append([int(t[0].rstrip(")"))] + [_num(v) for v in vals[:9]] + [vals[9]])
    cols = ["level", "Alpha", "Beta", "Gamma", "Delta", "Epsil", "Zeta", "Chi", "Phase", "Ampli", "Puckr"]
    backbone = [pd.DataFrame(bb[k], columns=cols) for k in sorted(bb)]
    # (E) grooves
    gro, on = [], False
    for line in txt:
        s = line.strip()
        if s.startswith("(E)"):
            on = True
            continue
        if on and s.startswith("("):
            break
        if on:
            m = re.match(r"^\s+(\d+\.\d)(.{7})(.*)$", line)
            if m:
                rest = m.group(3).ljust(64)
                cells = [rest[k:k + 8].strip() for k in range(0, 64, 8)]
                gro.append([float(m.group(1))] + [float(c) if c else float("nan") for c in cells])
    ncol = max((len(g) for g in gro), default=1) - 1
    gro = pd.DataFrame(gro).dropna(axis=1, how="all") if gro else pd.DataFrame()
    return {"bp": bp, "step": step, "axis": axis, "backbone": backbone, "groove_raw": gro}
