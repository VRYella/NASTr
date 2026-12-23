"""Central configuration for NASTr. All UI and analysis defaults live here."""
APP_NAME = "NASTr"
APP_SUBTITLE = "Nucleic Acid Structural Toolkit"
VERSION = "0.12.0-alpha"
AUTHOR = "Venkata Rajesh Yella"
DEFAULT_MODEL = 1
DEFAULT_MIN_BP = 4
DEFAULT_DNA_ONLY = False
DEFAULT_CURVES_FIT = True
MAX_UPLOAD_MB = 100
PLOT_HEIGHT = 390
PLOT_TEMPLATE = "plotly_white"
FONT_FAMILY = "Inter, Plus Jakarta Sans, Arial, sans-serif"
COLORS = {"primary": "#AC0808", "secondary": "#6B21A8", "success": "#15803D", "curves": "#C68642", "nuparm": "#0EA5E9", "muted": "#64748B", "background": "#F7F8FA", "border": "#D8DEE8", "text": "#1E293B"}
ENGINE_COLORS = {"3DNA": "#2563EB", "Curves+": "#16A34A", "NUPARM": "#DC6B25"}
NAVIGATION = ["Home", "Upload & Analyse", "Results & Download", "Documentation"]
PARAMETER_CATEGORIES = {
    "Base-pair geometry": {"description": "Relative geometry of paired nucleotide bases and NUPARM base-local pair descriptors.", "tables": ["bp", "bl"], "parameters": []},
    "Base-step geometry": {"description": "Relative translations and rotations between consecutive base pairs.", "tables": ["step"], "parameters": []},
    "Helical geometry": {"description": "Local helical rise, twist, inclination, tip and displacement descriptors.", "tables": ["helical", "step", "axis"], "parameters": []},
    "Groove geometry": {"description": "Major/minor groove widths and depths, retaining each engine's native definition.", "tables": ["groove"], "parameters": []},
    "Backbone geometry": {"description": "Sugar-phosphate torsions and sugar-pucker descriptors.", "tables": ["backbone"], "parameters": []},
    "Global geometry": {"description": "Global axis, observed curvature and overall molecular geometry descriptors.", "tables": ["axis", "global", "global_axis"], "parameters": []},
    "DNA mechanics and dynamics": {"description": "Sequence-intrinsic curvature, ensemble flexibility and effective harmonic stiffness.", "tables": ["curvature", "ensemble", "stiffness"], "parameters": []},
    "Intra-base geometry": {"description": "Per-nucleotide internal base geometry; a dedicated implementation is not yet available.", "tables": ["intra_base"], "parameters": []},
}
TABLE_LABELS = {"bp": "Base-pair parameters", "step": "Base-step parameters", "helical": "Helical parameters", "groove": "Groove parameters", "backbone": "Backbone parameters", "axis": "Global axis parameters"}
