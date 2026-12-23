"""nustruct_core: automatic detection of double-helical DNA in PDB files and
comparative structural analysis with Python re-implementations of the
3DNA, NUPARM and Curves+ approaches (base-pair/step parameters, groove
widths and groove depths)."""
from .detect import detect
from .pipeline import analyze_pdb, analyze_helix, native_check, export
from .curves import load_curves_library
from . import x3dna, nuparm, curves, compare, plots, native, multiplex
from .frames import Frame3D, NUPARMFrame, RigidTransform, rotation_exp, rotation_log

__version__ = "0.7.0-alpha"
