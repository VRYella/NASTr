"""Central configuration for NASTr ChimeraX Studio.
Preserves all original NASTr configuration keys while adding ChimeraX presets,
epistemic cutoffs, and external tool auto-discovery defaults.
"""
APP_NAME = "NASTr"
APP_SUBTITLE = "ChimeraX-Standard Nucleic Acid Structural, Epistemic & Mechanical Studio"
VERSION = "1.0.1-studio"
AUTHOR = "Venkata Rajesh Yella"

DEFAULT_MODEL = 1
DEFAULT_MIN_BP = 4
DEFAULT_DNA_ONLY = False
DEFAULT_CURVES_FIT = True
MAX_UPLOAD_MB = 200
PLOT_HEIGHT = 420
PLOT_TEMPLATE = "plotly_white"
FONT_FAMILY = "Inter, Plus Jakarta Sans, Segoe UI, Arial, sans-serif"

# Epistemic & scientific cutoffs
SINGULARITY_TWIST_DEG = 10.0
REG_LAMBDA_RAD = 0.08
CHAIN_BREAK_O3P_P_A = 2.2
RING_FIT_RMSD_WARN_A = 0.28
KINK_ANGLE_CUTOFF_DEG = 22.0
MAHALANOBIS_NON_HARMONIC = 4.5
DEFAULT_TEMP_K = 298.15

# Colorblind-safe Okabe-Ito-tuned studio palette
COLORS = {
    "primary": "#1D4ED8",
    "secondary": "#7C3AED",
    "success": "#059669",
    "curves": "#D97706",
    "nuparm": "#0284C7",
    "danger": "#DC2626",
    "muted": "#64748B",
    "background": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#0F172A",
}

ENGINE_COLORS = {
    "3DNA": "#2563EB",
    "Curves+": "#059669",
    "NUPARM": "#EA580C",
}

BASE_COLORS_OKABE = {
    "A": "#E69F00",  # warm amber
    "T": "#56B4E9",  # sky blue
    "U": "#56B4E9",
    "G": "#009E73",  # bluish green
    "C": "#CC79A7",  # reddish purple
    "MOD": "#F59E0B",  # bright gold highlight for modified bases
}

CHIMERAX_PRESETS = {
    "ChimeraX Studio Light": {
        "bg": "#F4F6F9", "hud_bg": "rgba(255,255,255,0.88)", "hud_fg": "#0F172A",
        "prot_color": "#94A3B8", "prot_opacity": 0.42, "surf_opacity": 0.22,
        "dna_backbone_a": "#1E3A8A", "dna_backbone_b": "#7C2D12",
        "axis_default": "#0EA5E9", "fog": True, "outline": True,
    },
    "ChimeraX Deep Slate": {
        "bg": "#0B1220", "hud_bg": "rgba(15,23,42,0.85)", "hud_fg": "#F8FAFC",
        "prot_color": "#64748B", "prot_opacity": 0.40, "surf_opacity": 0.20,
        "dna_backbone_a": "#38BDF8", "dna_backbone_b": "#FB7185",
        "axis_default": "#FBBF24", "fog": True, "outline": True,
    },
    "Publication White": {
        "bg": "#FFFFFF", "hud_bg": "rgba(248,250,252,0.92)", "hud_fg": "#0F172A",
        "prot_color": "#CBD5E1", "prot_opacity": 0.35, "surf_opacity": 0.16,
        "dna_backbone_a": "#0072B2", "dna_backbone_b": "#D55E00",
        "axis_default": "#009E73", "fog": False, "outline": True,
    },
    "Nucleosome Cinema": {
        "bg": "#090D16", "hud_bg": "rgba(17,24,39,0.86)", "hud_fg": "#E2E8F0",
        "prot_color": "#60A5FA", "prot_opacity": 0.50, "surf_opacity": 0.30,
        "dna_backbone_a": "#2DD4BF", "dna_backbone_b": "#F472B6",
        "axis_default": "#F97316", "fog": True, "outline": True,
    },
}

NAVIGATION = [
    "Studio Home",
    "Analyse & ChimeraX 3D",
    "Mechanics & Non-B",
    "Benchmark & CDI",
    "Reorient & Export",
    "Documentation",
]

PARAMETER_CATEGORIES = {
    "Base-pair geometry": {"description": "Relative geometry of paired bases and NUPARM local pair descriptors.", "tables": ["bp", "bl"], "parameters": []},
    "Base-step geometry": {"description": "Relative translations and rotations between consecutive base pairs.", "tables": ["step"], "parameters": []},
    "Helical geometry": {"description": "Local helical rise, twist, inclination, tip, displacement & singularity conditioning.", "tables": ["helical", "step", "axis"], "parameters": []},
    "Groove geometry": {"description": "Major/minor groove widths and depths (native Curves+ spline & P-P definitions).", "tables": ["groove"], "parameters": []},
    "Backbone geometry": {"description": "IUPAC backbone torsions, BI/BII state, Fourier sugar pucker & glycosidic conf.", "tables": ["backbone"], "parameters": []},
    "Mechanics & Stress": {"description": "Elastic strain dU (kBT), mode decomposition, non-harmonic flags & 4-mer flexibility.", "tables": ["strain", "tetramer"], "parameters": []},
    "Non-B & Topology": {"description": "Kinks, bulges, G/I-quadruplexes, C:C+ i-motifs & analytical Gauss writhe.", "tables": ["quartets", "imotif", "kinks"], "parameters": []},
}

TABLE_LABELS = {"bp": "Base-pair parameters", "step": "Base-step parameters", "helical": "Helical parameters", "groove": "Groove parameters", "backbone": "Backbone parameters", "axis": "Global axis parameters"}
