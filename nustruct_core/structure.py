"""PDB reading and nucleotide recognition.

Standard base geometries and the residue-name list (data/baselist.dat) are
taken from 3DNA v2.4 (config/Atomic_?.pdb, config/baselist.dat), distributed
under the BSD 3-Clause licence (Lu & Olson, 2003, 2008).
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from .geometry import lsfit

# Standard bases in the base reference frame (Olson et al., 2001), from 3DNA.
STD_BASES = {
    "A": {"C1'": (-2.479, 5.346, 0.0), "N9": (-1.291, 4.498, 0.0), "C8": (0.024, 4.897, 0.0),
          "N7": (0.877, 3.902, 0.0), "C5": (0.071, 2.771, 0.0), "C6": (0.369, 1.398, 0.0),
          "N6": (1.611, 0.909, 0.0), "N1": (-0.668, 0.532, 0.0), "C2": (-1.912, 1.023, 0.0),
          "N3": (-2.320, 2.290, 0.0), "C4": (-1.267, 3.124, 0.0)},
    "G": {"C1'": (-2.477, 5.399, 0.0), "N9": (-1.289, 4.551, 0.0), "C8": (0.023, 4.962, 0.0),
          "N7": (0.870, 3.969, 0.0), "C5": (0.071, 2.833, 0.0), "C6": (0.424, 1.460, 0.0),
          "O6": (1.554, 0.955, 0.0), "N1": (-0.700, 0.641, 0.0), "C2": (-1.999, 1.087, 0.0),
          "N2": (-2.949, 0.139, -0.001), "N3": (-2.342, 2.364, 0.001), "C4": (-1.265, 3.177, 0.0)},
    "C": {"C1'": (-2.477, 5.402, 0.0), "N1": (-1.285, 4.542, 0.0), "C2": (-1.472, 3.158, 0.0),
          "O2": (-2.628, 2.709, 0.001), "N3": (-0.391, 2.344, 0.0), "C4": (0.837, 2.868, 0.0),
          "N4": (1.875, 2.027, 0.001), "C5": (1.056, 4.275, 0.0), "C6": (-0.023, 5.068, 0.0)},
    "T": {"C1'": (-2.481, 5.354, 0.0), "N1": (-1.284, 4.500, 0.0), "C2": (-1.462, 3.135, 0.0),
          "O2": (-2.562, 2.608, 0.0), "N3": (-0.298, 2.407, 0.0), "C4": (0.994, 2.897, 0.0),
          "O4": (1.944, 2.119, 0.0), "C5": (1.106, 4.338, 0.0), "C7": (2.466, 4.961, 0.001),
          "C6": (-0.024, 5.057, 0.0)},
    "U": {"C1'": (-2.481, 5.354, 0.0), "N1": (-1.284, 4.500, 0.0), "C2": (-1.462, 3.131, 0.0),
          "O2": (-2.563, 2.608, 0.0), "N3": (-0.302, 2.397, 0.0), "C4": (0.989, 2.884, 0.0),
          "O4": (1.935, 2.094, -0.001), "C5": (1.089, 4.311, 0.0), "C6": (-0.024, 5.053, 0.0)},
}
PURINE_RING = ["C4", "N3", "C2", "N1", "C6", "C5", "N7", "C8", "N9"]   # 3DNA RA_LIST
PYRIMIDINE_RING = ["C4", "N3", "C2", "N1", "C6", "C5"]
# perimeter order (used for ring normals by successive cross products)
PURINE_CYCLE = ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"]
PYRIMIDINE_CYCLE = ["N1", "C2", "N3", "C4", "C5", "C6"]
WC_PAIRS = {"AT", "TA", "GC", "CG", "AU", "UA"}


def _load_baselist():
    names = {}
    path = Path(__file__).with_name("data") / "baselist.dat"
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            names[parts[0].upper()] = parts[1]
    return names


BASELIST = _load_baselist()


@dataclass
class Residue:
    chain: str
    resseq: int
    icode: str
    resname: str
    atoms: dict = field(default_factory=dict)      # name -> np.array(3)
    order: int = 0                                   # order of appearance
    base: str = ""                                   # parent base letter A/C/G/T/U
    modified: bool = False
    # filled by frames()
    R: np.ndarray = None                             # 3DNA standard frame (columns x,y,z)
    o: np.ndarray = None
    fit_rms: float = None
    fitted: dict = None                              # standard atoms superposed on residue

    @property
    def label(self):
        ic = self.icode.strip()
        return f"{self.chain}:{self.base}{self.resseq}{ic}"

    @property
    def is_purine(self):
        return self.base in ("A", "G")

    @property
    def is_rna(self):
        return "O2'" in self.atoms

    def get(self, name):
        return self.atoms.get(name)


def _clean_atom_name(name):
    return name.strip().replace("*", "'")


def _open_text(path):
    import gzip
    p = str(path)
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def _is_cif(path):
    p = str(path).lower()
    if p.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")):
        return True
    with _open_text(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            return s.startswith("data_")
    return False


def _cif_tokens(line):
    """Split one mmCIF data line into tokens (quotes protect atom names such as "O5'")."""
    out, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c.isspace():
            i += 1
        elif c in "'\"":
            j = i + 1
            while j < n and not (line[j] == c and (j + 1 == n or line[j + 1].isspace())):
                j += 1
            out.append(line[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            out.append(line[i:j])
            i = j
    return out


def read_cif(path, model=1):
    """Minimal mmCIF reader for the _atom_site loop (author numbering preferred)."""
    import warnings
    cols, rows = [], []
    with _open_text(path) as fh:
        in_loop = in_atoms = False
        for line in fh:
            s = line.rstrip("\n")
            st = s.strip()
            if st == "loop_":
                in_loop, in_atoms, cols = True, False, []
                continue
            if in_loop and st.startswith("_"):
                if st.startswith("_atom_site."):
                    cols.append(st.split()[0][len("_atom_site."):])
                    in_atoms = True
                elif not in_atoms:
                    continue
                else:
                    in_loop = in_atoms = False
                continue
            if in_atoms:
                if not st or st.startswith("#") or st.startswith("loop_") or st.startswith("_") \
                        or st.startswith("data_"):
                    if rows or st.startswith("#"):
                        break
                    continue
                tok = _cif_tokens(s)
                if len(tok) == len(cols):
                    rows.append(tok)
    ix = {c: k for k, c in enumerate(cols)}
    need = ["Cartn_x", "Cartn_y", "Cartn_z"]
    if not rows or any(c not in ix for c in need):
        raise ValueError(f"no _atom_site records found in {path}")

    def col(row, *names, default=""):
        for nme in names:
            if nme in ix and row[ix[nme]] not in ("?", "."):
                return row[ix[nme]]
        return default
    models = sorted({int(col(r, "pdbx_PDB_model_num", default="1") or 1) for r in rows})
    if model not in models:
        warnings.warn(f"model {model} not found in {path}; using model {models[0]}")
        model = models[0]
    residues, index = [], {}
    for r in rows:
        if col(r, "group_PDB", default="ATOM") not in ("ATOM", "HETATM"):
            continue
        if int(col(r, "pdbx_PDB_model_num", default="1") or 1) != model:
            continue
        alt = col(r, "label_alt_id", default="")
        if alt not in ("", "A", "1"):
            continue
        name = col(r, "auth_atom_id", "label_atom_id").replace("*", "'")
        resname = col(r, "auth_comp_id", "label_comp_id")
        chain = col(r, "auth_asym_id", "label_asym_id", default=" ")
        try:
            resseq = int(col(r, "auth_seq_id", "label_seq_id", default="0"))
            xyz = np.array([float(r[ix["Cartn_x"]]), float(r[ix["Cartn_y"]]), float(r[ix["Cartn_z"]])])
        except ValueError:
            continue
        icode = col(r, "pdbx_PDB_ins_code", default=" ") or " "
        key = (chain, resseq, icode, resname)
        if key not in index:
            index[key] = len(residues)
            residues.append(Residue(chain, resseq, icode, resname, order=len(residues)))
        residues[index[key]].atoms.setdefault(name, xyz)
    return residues


def read_structure(path, model=1):
    """Read a PDB or mmCIF file (optionally gzip-compressed)."""
    return read_cif(path, model) if _is_cif(path) else read_pdb(path, model)


def _model_numbers(path):
    nums = []
    with _open_text(path) as fh:
        for line in fh:
            if line.startswith("MODEL"):
                try:
                    nums.append(int(line[10:14]))
                except ValueError:
                    nums.append(len(nums) + 1)
    return nums


def read_pdb(path, model=1):
    """Read ATOM/HETATM records of one model; keeps altloc ' ' or the first one.
    If the requested model number does not exist (for example a single-model
    file whose only MODEL record is numbered 12), the first model is read."""
    import warnings
    nums = _model_numbers(path)
    if nums and model not in nums:
        warnings.warn(f"model {model} not found in {path}; using model {nums[0]}")
        model = nums[0]
    residues, index = [], {}
    current_model, seen_model = 1, False
    with _open_text(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec.startswith("MODEL"):
                seen_model = True
                try:
                    current_model = int(line[10:14])
                except ValueError:
                    current_model += 1
                continue
            if rec.startswith("ENDMDL"):
                if seen_model and current_model == model:
                    break
                continue
            if rec not in ("ATOM  ", "HETATM"):
                continue
            if seen_model and current_model != model:
                continue
            alt = line[16]
            if alt not in (" ", "A", "1"):
                continue
            name = _clean_atom_name(line[12:16])
            resname = line[17:20].strip()
            chain = line[21]
            try:
                resseq = int(line[22:26])
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
            icode = line[26]
            key = (chain, resseq, icode, resname)
            if key not in index:
                index[key] = len(residues)
                residues.append(Residue(chain, resseq, icode, resname, order=len(residues)))
            res = residues[index[key]]
            res.atoms.setdefault(name, xyz)
    return residues


def identify_base(res):
    """Assign the parent base (A/C/G/T/U) or '' if the residue is not a nucleotide."""
    a = res.atoms
    letter = BASELIST.get(res.resname.upper(), "")
    has_pur = sum(n in a for n in PURINE_RING) >= 8
    has_pyr = sum(n in a for n in PYRIMIDINE_RING) == 6
    if not (has_pur or has_pyr) or "C1'" not in a:
        return ""
    if letter and letter.upper() in "ACGTU":
        base = letter.upper()
        res.modified = letter.islower()
        if base in "AG" and not has_pur:
            base = ""
        if base in "CTU" and has_pur:
            base = ""
        if base:
            return base
    # fall back on characteristic atoms
    res.modified = True
    if has_pur:
        if "O6" in a:
            return "G"
        return "A"
    if "N4" in a:
        return "C"
    if "C7" in a or "C5M" in a:
        return "T"
    return "U"


def nucleotides(residues):
    """Keep residues recognised as nucleotides and fit the standard base
    (ring atoms only, as in 3DNA) to obtain the base reference frame."""
    out = []
    for res in residues:
        b = identify_base(res)
        if not b:
            continue
        res.base = b
        if "C5M" in res.atoms and "C7" not in res.atoms:
            res.atoms["C7"] = res.atoms["C5M"]
        ring = PURINE_RING if res.is_purine else PYRIMIDINE_RING
        names = [n for n in ring if n in res.atoms]
        std = STD_BASES[b]
        R, t, rms = lsfit([std[n] for n in names], [res.atoms[n] for n in names])
        res.R, res.o, res.fit_rms = R, t, rms
        res.fitted = {n: R @ np.array(x) + t for n, x in std.items()}
        out.append(res)
    return out
