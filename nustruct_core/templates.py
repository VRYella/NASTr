"""Authoritative standard base-frame template & modified-base alias loader.

Loads bundled Olson (2001) Atomic_*.pdb and baselist.dat (from x3dna-v2.4),
NUPARM *Variants.name dictionaries, and Curves+ standard_b.lib from
`nustruct_core/data/templates/`. Extensible with user-supplied paths.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

TEMPLATE_DIR = Path(__file__).resolve().parent / "data" / "templates"

PURINE_RING_ATOMS = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
PYRIMIDINE_RING_ATOMS = ("N1", "C2", "N3", "C4", "C5", "C6")

# Supplemental epigenetic / damaged / RNA-analog mappings not always in legacy lists
EXTRA_MODIFIED_MAP: Dict[str, str] = {
    "5MC": "C", "M5C": "C", "5CM": "C", "DCZ": "C", "DMC": "C", "OMC": "C",
    "5HC": "C", "HMC": "C", "5FC": "C", "5CC": "C", "CBR": "C", "CBV": "C", "DOC": "C",
    "5MU": "T", "BRU": "U", "5BU": "U", "PSU": "U", "H2U": "U", "OMU": "U",
    "UR3": "U", "4SU": "U", "2SU": "U", "DHU": "U", "THM": "T", "DTH": "T",
    "M6A": "A", "6MA": "A", "DAX": "A", "OMA": "A", "1MA": "A", "2MA": "A",
    "3MA": "A", "I6A": "A", "MIA": "A", "T6A": "A", "A2M": "A",
    "M7G": "G", "7MG": "G", "8OG": "G", "DG8": "G", "OMG": "G", "2MG": "G",
    "M2G": "G", "1MG": "G", "6OG": "G", "G7M": "G", "YG": "G", "YYG": "G",
    "I": "G", "DI": "G", "RI": "G", "INO": "G", "IG": "G",
    "LNA": "C", "LCA": "A", "LCG": "G", "LCT": "T",
}

CANONICAL_SET = {"A", "C", "G", "T", "U", "DA", "DC", "DG", "DT", "DU", "RA", "RC", "RG", "RU"}


def _parse_atomic_pdb(path: Path) -> Dict[str, np.ndarray]:
    atoms: Dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            aname = line[12:16].strip().upper().replace("*", "'")
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            atoms[aname] = np.array([x, y, z], dtype=np.float64)
    return atoms


@lru_cache(maxsize=4)
def load_standard_templates(template_dir: str | None = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Loads Olson (2001) standard base templates (A, C, G, T, U, I, 5MC, 5CM, 3MA)."""
    root = Path(template_dir) if template_dir else TEMPLATE_DIR
    out: Dict[str, Dict[str, np.ndarray]] = {}
    if not root.exists():
        return out
    for key in ("A", "C", "G", "T", "U", "I", "5MC", "5CM", "3MA"):
        p = root / f"Atomic_{key}.pdb"
        if p.exists():
            atoms = _parse_atomic_pdb(p)
            if atoms:
                out[key] = atoms
    return out


@lru_cache(maxsize=4)
def load_modified_base_map(template_dir: str | None = None) -> Dict[str, str]:
    """Merges x3dna baselist.dat, NUPARM *Variants.name, and curated epigenetic aliases."""
    root = Path(template_dir) if template_dir else TEMPLATE_DIR
    mapping: Dict[str, str] = {}

    # 1. NUPARM variant lists
    nuparm_files = {
        "AdeVariants.name": "A",
        "CytVariants.name": "C",
        "GuaVariants.name": "G",
        "UraVariants.name": "U",
    }
    for fname, default_parent in nuparm_files.items():
        p = root / fname
        if p.exists():
            for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
                tok = raw.strip().upper()
                if not tok or tok.startswith("#"):
                    continue
                if tok in {"T", "DT", "DT5", "DT3", "THY", "RT", "5MU"}:
                    mapping[tok] = "T"
                else:
                    mapping[tok] = default_parent

    # 2. x3dna baselist.dat (771 entries)
    bl = root / "baselist.dat"
    if not bl.exists():
        bl = root.parent / "baselist.dat"
    if bl.exists():
        for raw in bl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                res, code = parts[0].upper(), parts[1].upper()
                if code in ("A", "C", "G", "T", "U"):
                    mapping[res] = code
                elif code == "P":  # Pseudouridine
                    mapping[res] = "U"

    # 3. Curated epigenetic/damaged overrides
    mapping.update(EXTRA_MODIFIED_MAP)
    return mapping


def canonicalize_residue(resname: str) -> Tuple[str, bool, bool]:
    """Return `(canonical_base, is_modified, is_purine)` without dropping HETATM bases."""
    r = resname.strip().upper()
    if r in ("A", "DA", "RA", "ADE", "DA3", "DA5", "RA3", "RA5"):
        return "A", False, True
    if r in ("G", "DG", "RG", "GUA", "DG3", "DG5", "RG3", "RG5"):
        return "G", False, True
    if r in ("C", "DC", "RC", "CYT", "DC3", "DC5", "RC3", "RC5"):
        return "C", False, False
    if r in ("T", "DT", "RT", "THY", "DT3", "DT5"):
        return "T", False, False
    if r in ("U", "DU", "RU", "URA", "URI", "DU3", "DU5", "RU3", "RU5"):
        return "U", False, False
    mmap = load_modified_base_map()
    if r in mmap:
        c = mmap[r]
        return c, r not in CANONICAL_SET, c in ("A", "G")
    return r, True, False


def template_inventory() -> Dict[str, object]:
    tpls = load_standard_templates()
    mmap = load_modified_base_map()
    return {
        "template_dir": str(TEMPLATE_DIR),
        "templates_loaded": sorted(tpls.keys()),
        "n_modified_aliases": len(mmap),
        "has_curves_standard_b_lib": (TEMPLATE_DIR / "standard_b.lib").exists(),
        "has_baselist_dat": (TEMPLATE_DIR / "baselist.dat").exists(),
    }
