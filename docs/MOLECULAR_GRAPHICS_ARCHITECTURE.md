# NASTr molecular graphics architecture (0.7.0-alpha)

## Library responsibilities

| Library | NASTr responsibility | Primary output | Scope boundary |
|---|---|---|---|
| Matplotlib | Publication-oriented scientific plots and carefully controlled 2D/3D geometry figures | PNG, PDF, SVG, TIFF (through Matplotlib backends) | Not the primary interactive molecular viewer |
| Plotly | Browser-interactive parameter plots and atomistic coordinate inspection | Interactive HTML/Streamlit figure | Large atom counts require display limits; not a full molecular graphics system |
| PyVista | Preferred mesh-based molecular rendering and scene construction | Interactive desktop/off-screen VTK scene | Optional dependency; Streamlit embedding needs an appropriate bridge or rendered image |
| VTK | Rendering engine and direct fallback when PyVista is absent | Off-screen RGB render and 3D actors | Headless rendering depends on the VTK graphics backend |
| RDKit | 2D chemical-component/ligand depiction from SMILES or RDKit molecules | SVG and chemical depiction | Not used to calculate DNA base-pair or helical parameters |
| svgwrite | Editable vector diagrams of validated coordinate frames and geometric annotations | SVG | Diagram layer, not a molecular coordinate parser |

Matplotlib and Plotly are core dependencies. PyVista, VTK, RDKit, svgwrite and SciPy are listed in `requirements-visualization.txt` to keep a lighter installation possible.

## Current atomistic viewer

`nustruct_core.molecular_graphics.extract_atoms()` reads atom coordinates from NASTr's PDB/mmCIF parser, including protein and ligand atoms represented in the input model. Element coding is derived from residue/atom identifiers. Hydrogen display is optional.

The Plotly backend groups atoms by element and can display candidate bonds and phosphate/C1-prime backbone traces. The direct VTK backend constructs element-specific sphere glyphs and tube-rendered candidate bonds. PyVista uses the same extracted atom records and bond candidates.

### Critical connectivity qualification

The current fallback bond model uses distance, covalent radii, chain identity and residue adjacency. It is **heuristic**. It must not be treated as an authoritative chemical graph, hydrogen-bond assignment, ligand-binding interaction, or mechanistic evidence. A future release should read explicit PDB `CONECT` records and mmCIF chemical-component bond dictionaries, with provenance for each bond source.

## Coordinate and chemical conventions

- Atomic coordinates are displayed in Å.
- Element colours are presentation choices, not atom-type or force-field assignments.
- Sphere radii are scaled van der Waals-like display radii, not calibrated physical surfaces.
- Candidate bond lengths and cutoffs are visualization heuristics.
- Molecular surface generation, solvent-accessible surfaces, electrostatic potential, aromaticity and protonation-state assignment are not claimed by this module.
- NASTr's structural parameter engine remains separate from the molecular rendering layer. Rendering must not modify input coordinates or analysis results.

## RDKit use

RDKit is used for ligand/chemical-component 2D depiction from SMILES. It is not used to reinterpret nucleotide chemistry or calculate nucleic-acid base-pair frames. A future ligand 3D workflow must preserve supplied experimental coordinates when available and distinguish generated conformers from experimentally observed poses.

## SVG coordinate-frame export

The frame exporter accepts only validated `Frame3D` objects. NUPARM native frames that fail SO(3) validation cannot be silently exported as orthonormal triads. This maintains the distinction between native non-orthogonal axes and proper rigid-body frames.

## Environment and validation

- `requirements-visualization.txt` contains optional graphics dependencies.
- The Plotly atomistic view, Matplotlib profile helper, RDKit SVG depiction, SVG frame exporter and direct VTK off-screen renderer have regression tests.
- In the current build environment, VTK and RDKit are available and were smoke-tested. PyVista could not be installed because package-index network access was unavailable; its integration is therefore source-tested but not runtime-tested in this environment.
- Streamlit is not installed in the build environment; UI modules were syntax-compiled but not live browser-tested.

## Phase 5: chemically aware molecular representation

The atomistic Plotly view now resolves covalent connectivity using a tiered
strategy. Explicit PDB `CONECT` records are mapped through PDB atom serials.
For standard DNA/RNA residues, a conservative atom-name connectivity template
covers phosphate, sugar and canonical base-ring bonds. Standard protein
backbone templates and sequential peptide/phosphodiester links are also
supported. Unknown ligands and modified residues are not assigned bonds by a
generic distance heuristic in this path. The earlier distance-based routine
remains available as a separately labelled visualization fallback only.

The nucleotide ring overlay is built from canonical atom-name templates and is
not a hydrogen-bond or base-pair assignment. Hydrogen bonds require donor /
acceptor chemistry and, where applicable, hydrogen positions and angular
criteria; they are not inferred by this ring overlay. PDB CONECT records are
supported in this release. Full mmCIF `_struct_conn` and Chemical Component
Dictionary (CCD) bond-order integration remains a subsequent task.

The viewer accepts a selected residue label and highlights its atoms. It also
reports connectivity provenance and the number of rendered nucleobase-ring
edges. These annotations are visualization aids; they do not change the
underlying structural geometry calculations.

## Phase 6: mmCIF connectivity and conservative template policy

NASTr now reads two explicit connectivity categories when present in mmCIF:

- `_struct_conn`: covalent, disulfide and modified-residue covalent links, with
  model and partner atom identifiers resolved to the selected atom records.
- `_chem_comp_bond`: embedded component atom pairs and deposited bond-order
  labels (`SING`, `DOUB`, `TRIP`, `AROM`, etc.). These are used only for the
  matching component ID and atom names.

Connectivity records retain provenance and, where provided by `_chem_comp_bond`,
bond-order labels. The existing renderer still draws bonds as lines and does not
yet render bond order as multiple cylinders or aromatic rings as delocalized
representations. mmCIF component bond information is not guaranteed to be
embedded in every coordinate file; external Chemical Component Dictionary
resolution remains a future task.

The standard nucleotide template policy was also tightened: only recognized
canonical residue names receive canonical A/G/C/T/U templates. An unknown
modified nucleotide is no longer silently assigned a uracil-like template based
only on the presence of C1' and N1/N9 atoms. This avoids asserting connectivity
for modified bases without chemical-component evidence.
