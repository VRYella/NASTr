"""Central, auditable registry of NASTr structural parameters.

The registry distinguishes mathematical scope from similarly named columns.
Only parameters mapped to a currently implemented result table are marked
implemented. Missing capabilities are explicitly represented as planned.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

@dataclass(frozen=True)
class Parameter:
    id: str
    label: str
    category: str
    scope: str
    unit: str
    description: str
    engine_columns: dict[str, tuple[str, str]]  # engine -> (table, column)
    comparability: str = "method_specific"
    status: str = "implemented"
    reference: str = ""

# The table/column map is intentionally explicit: no matching by label alone.
PARAMETERS = [
    # Base-pair geometry
    Parameter("bp_shear", "Shear", "Base-pair geometry", "base_pair", "Å", "Translation along the base-pair x-axis.", {"3DNA":("bp","Shear"),"Curves+":("bp","Shear")}, "convention_sensitive", reference="3DNA; Curves+"),
    Parameter("bp_stretch", "Stretch", "Base-pair geometry", "base_pair", "Å", "Translation along the base-pair y-axis.", {"3DNA":("bp","Stretch"),"Curves+":("bp","Stretch")}, "convention_sensitive"),
    Parameter("bp_stagger", "Stagger", "Base-pair geometry", "base_pair", "Å", "Translation along the base-pair z-axis.", {"3DNA":("bp","Stagger"),"Curves+":("bp","Stagger")}, "convention_sensitive"),
    Parameter("bp_buckle", "Buckle", "Base-pair geometry", "base_pair", "°", "Angular deformation about the base-pair x-axis.", {"3DNA":("bp","Buckle"),"Curves+":("bp","Buckle"),"NUPARM":("bp","Buckle")}, "convention_sensitive"),
    Parameter("bp_propeller", "Propeller", "Base-pair geometry", "base_pair", "°", "Relative propeller-like rotation of paired bases.", {"3DNA":("bp","Propeller"),"Curves+":("bp","Propeller"),"NUPARM":("bp","Propeller")}, "convention_sensitive"),
    Parameter("bp_opening", "Opening", "Base-pair geometry", "base_pair", "°", "Opening rotation between paired bases.", {"3DNA":("bp","Opening"),"Curves+":("bp","Opening")}, "convention_sensitive"),
    # NUPARM base-local pair measures
    Parameter("nu_openan", "OpenAn", "Base-pair geometry", "base_pair", "°", "NUPARM opening angle from C6/C8–C1′ vectors.", {"NUPARM":("bp","OpenAn")}, "method_specific"),
    Parameter("nu_lambda1", "Lambda1", "Base-pair geometry", "base_pair", "°", "First glycosidic lambda-type angle.", {"NUPARM":("bp","Lambda1")}, "method_specific"),
    Parameter("nu_lambda2", "Lambda2", "Base-pair geometry", "base_pair", "°", "Second glycosidic lambda-type angle.", {"NUPARM":("bp","Lambda2")}, "method_specific"),
    Parameter("nu_c1c1", "C1′–C1′", "Base-pair geometry", "base_pair", "Å", "Distance between paired sugar C1′ atoms.", {"NUPARM":("bp","C1'-C1'")}, "method_specific"),
    Parameter("nu_c8c6", "C8–C6", "Base-pair geometry", "base_pair", "Å", "Distance between purine C8 and pyrimidine C6 atoms.", {"NUPARM":("bp","C8-C6")}, "method_specific"),
    *[Parameter(f"nu_bl_{n.lower()}", f"Base-local {n}", "Base-pair geometry", "base_pair", "Å" if n in ("Shear","Stretch","Stagger") else "°", f"NUPARM base-local representation: {n}.", {"NUPARM":("bl",n)}, "method_specific") for n in ("Buckle","Open","Propel","Stagger","Shear","Stretch")],
    # Base-step geometry
    *[Parameter(f"step_{n.lower()}", n, "Base-step geometry", "base_step", "Å" if n in ("Shift","Slide","Rise") else "°", f"Relative translation/rotation between consecutive base-pair frames: {n}.", {e:("step",n) for e in ("3DNA","Curves+","NUPARM")}, "convention_sensitive") for n in ("Shift","Slide","Rise","Tilt","Roll","Twist")],
    Parameter("nu_cup", "Cup", "Base-step geometry", "base_step", "°", "NUPARM Cup descriptor derived from base-local parameters.", {"NUPARM":("step","Cup")}, "method_specific"),
    # Helical parameters
    Parameter("h_rise", "Helical rise", "Helical geometry", "helical", "Å", "Local helical rise; native column names differ by engine.", {"3DNA":("helical","h-Rise"),"Curves+":("helical","h-Rise"),"NUPARM":("helical","dz")}, "convention_sensitive"),
    Parameter("h_twist", "Helical twist", "Helical geometry", "helical", "°", "Local helical twist; native column names differ by engine.", {"3DNA":("helical","h-Twist"),"Curves+":("helical","h-Twist"),"NUPARM":("helical","H-Twist")}, "convention_sensitive"),
    Parameter("curves_h_ris_step", "Curves+ H-Ris (step table)", "Helical geometry", "helical", "Å", "Curves+ native H-Ris column retained in the base-step table.", {"Curves+":("step","H-Ris")}, "method_specific"),
    Parameter("curves_h_twi_step", "Curves+ H-Twi (step table)", "Helical geometry", "helical", "°", "Curves+ native H-Twi column retained in the base-step table.", {"Curves+":("step","H-Twi")}, "method_specific"),
    Parameter("h_inclination", "Inclination", "Helical geometry", "helical", "°", "Inclination of local base-pair orientation relative to helical axis.", {"3DNA":("helical","Incl"),"NUPARM":("helical","Inclination"),"Curves+":("axis","Inclin")}, "convention_sensitive"),
    Parameter("h_tip", "Tip", "Helical geometry", "helical", "°", "Tip angle relative to local helical axis.", {"3DNA":("helical","Tip"),"NUPARM":("helical","Tip"),"Curves+":("axis","Tip")}, "convention_sensitive"),
    Parameter("h_xdisp", "X displacement", "Helical geometry", "helical", "Å", "Displacement along local helical x direction.", {"3DNA":("helical","X-disp"),"NUPARM":("helical","dx"),"Curves+":("axis","Xdisp")}, "convention_sensitive"),
    Parameter("h_ydisp", "Y displacement", "Helical geometry", "helical", "Å", "Displacement along local helical y direction.", {"3DNA":("helical","Y-disp"),"NUPARM":("helical","dy"),"Curves+":("axis","Ydisp")}, "convention_sensitive"),
    Parameter("axis_bend", "Axis bend", "Global geometry", "global", "°", "Curves+ local axis-bending parameter.", {"Curves+":("axis","Ax-bend")}, "method_specific"),
    *[Parameter(f"nu_global_{n.lower()}", f"NUPARM global {n}", "Global geometry", "global", "°" if n in ("Inclin","Tip","Twist") else "Å", f"NUPARM global geometry descriptor: {n}.", {"NUPARM":("global",n)}, "method_specific") for n in ("Inclin","Tip","Twist","dx","dy","dz")],
    # Grooves
    Parameter("minor_pp", "Minor groove P–P width", "Groove geometry", "groove", "Å", "Raw phosphate-to-phosphate minor groove width (3DNA).", {"3DNA":("groove","minor_PP")}, "method_specific"),
    Parameter("minor_refined", "Minor groove refined width", "Groove geometry", "groove", "Å", "Refined minor groove width from 3DNA phosphate geometry.", {"3DNA":("groove","minor_refined")}, "method_specific"),
    Parameter("major_pp", "Major groove P–P width", "Groove geometry", "groove", "Å", "Raw phosphate-to-phosphate major groove width (3DNA).", {"3DNA":("groove","major_PP")}, "method_specific"),
    Parameter("major_refined", "Major groove refined width", "Groove geometry", "groove", "Å", "Refined major groove width from 3DNA phosphate geometry.", {"3DNA":("groove","major_refined")}, "method_specific"),
    *[Parameter(f"curves_{n.lower()}", n, "Groove geometry", "groove", "Å", f"Curves+ {n} groove descriptor.", {"Curves+":("groove",n)}, "method_specific") for n in ("W12","D12","W21","D21")],
    # Backbone
    *[Parameter(f"bb_{n.lower()}", n, "Backbone geometry", "backbone", "°", f"Backbone torsion {n}.", {"Curves+":("backbone",n)}, "method_specific") for n in ("Alpha","Beta","Gamma","Delta","Epsil","Zeta","Chi")],
    Parameter("sugar_phase", "Sugar pucker phase", "Backbone geometry", "backbone", "°", "Pseudorotation phase angle.", {"Curves+":("backbone","Phase")}, "method_specific"),
    Parameter("sugar_amplitude", "Sugar pucker amplitude", "Backbone geometry", "backbone", "°", "Pseudorotation amplitude.", {"Curves+":("backbone","Ampli")}, "method_specific"),
    Parameter("sugar_puckr", "Sugar pucker", "Backbone geometry", "categorical", "class", "Curves+ sugar-pucker classification.", {"Curves+":("backbone","Puckr")}, "method_specific"),
    # Explicit planned fields, not selectable as calculated outputs.
    Parameter("intra_base_geom", "Intra-base geometry", "Intra-base geometry", "intra_base", "mixed", "Per-nucleotide base planarity and internal ring geometry; not currently calculated as a dedicated output.", {}, "not_comparable", "planned"),
    Parameter("groove_depth_advanced", "Groove depth (Curves+ spline)", "Groove geometry", "groove", "Å", "Curves+ spline-derived groove depth; W12/D12 and W21/D21 remain source-specific.", {"Curves+":("groove","D12")}, "method_specific"),
    Parameter("global_curvature", "Observed structural curvature", "Advanced DNA geometry", "base_pair_centerline", "Å⁻¹", "Discrete curvature of the ordered base-pair midpoint trace from the supplied structure.", {}, "coordinate_derived"),
    Parameter("intrinsic_curvature_bmht", "Sequence-intrinsic curvature (BMHT)", "Advanced DNA geometry", "sequence_model", "Å⁻¹ / degrees", "Empirical sequence-directed curvature prediction from the BMHT dinucleotide roll/tilt/twist wedge model.", {}, "model_specific"),
    Parameter("wedge_roll_bmht", "BMHT roll wedge", "Advanced DNA geometry", "dinucleotide", "°", "Sequence-dependent roll component from the BMHT empirical wedge model.", {}, "model_specific"),
    Parameter("wedge_tilt_bmht", "BMHT tilt wedge", "Advanced DNA geometry", "dinucleotide", "°", "Sequence-dependent tilt component from the BMHT empirical wedge model.", {}, "model_specific"),
    Parameter("dynamic_rmsf", "Nucleotide C1′ RMSF", "DNA dynamics", "nucleotide_ensemble", "Å", "Positional RMS fluctuation after Kabsch alignment of common nucleotide C1′ anchors across coordinate models.", {}, "ensemble_derived"),
    Parameter("base_normal_fluctuation", "Base-normal angular fluctuation", "DNA dynamics", "nucleotide_ensemble", "°", "RMS angular deviation of base-plane normals across aligned coordinate models.", {}, "ensemble_derived"),
    Parameter("effective_stiffness", "Effective harmonic stiffness", "DNA mechanics", "base_pair_step_ensemble", "kcal mol⁻¹ mixed-unit⁻²", "kBT times inverse within-step ensemble covariance; approximate and ensemble-dependent.", {}, "ensemble_model_derived"),
]

REGISTRY = {p.id: p for p in PARAMETERS}
ENGINE_ORDER = ("3DNA", "Curves+", "NUPARM")

def available_parameters(engine: str, tables: dict) -> dict[str, list[Parameter]]:
    out: dict[str, list[Parameter]] = {}
    for p in PARAMETERS:
        if p.status != "implemented" or engine not in p.engine_columns:
            continue
        table, col = p.engine_columns[engine]
        if table in tables and hasattr(tables[table], "columns") and col in tables[table].columns:
            out.setdefault(p.category, []).append(p)
    return out

def registry_frame():
    rows=[]
    for p in PARAMETERS:
        rows.append({"id":p.id,"parameter":p.label,"category":p.category,"scope":p.scope,"unit":p.unit,
                     "status":p.status,"comparability":p.comparability,
                     "engines":"; ".join(f"{e}:{t}.{c}" for e,(t,c) in p.engine_columns.items()),
                     "description":p.description,"reference":p.reference})
    import pandas as pd
    return pd.DataFrame(rows)

def export_registry_json(path):
    import json
    with open(path,"w",encoding="utf-8") as f:
        json.dump([asdict(p) for p in PARAMETERS],f,indent=2,ensure_ascii=False)
