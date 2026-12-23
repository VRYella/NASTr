# NASTr — Nucleic Acid Structural Toolkit

**Version:** 0.4.0-alpha

Streamlit application and Python framework for conventional and advanced nucleic-acid structural analysis.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Current functionality

- Four-page Streamlit interface: Home; Upload & Analyse; Results & Download; Documentation.
- PDB/mmCIF upload and RCSB PDB identifier retrieval.
- Radio-based structure-source, analysis-scope and interaction-mode selection; multi-select 3DNA-style, Curves+-style and NUPARM-style geometry engines.
- Tunable whole-structure interaction thresholds for base-centroid neighbourhoods, donor–acceptor distances, D–H···A angles and quartet planarity.
- Central parameter registry (`parameter_registry.py`) with explicit scope, units, engine/table/column mapping, implementation status and comparability class.
- Engine-specific CSV/TSV/JSON exports and a combined Excel workbook with a compatibility manifest.
- Sequence-aware structure comparison using global alignment, residue-mapped parameter comparisons, angular wrapping and pair-origin Kabsch RMSD.
- Whole-structure nucleotide interaction network analysis, including multi-partner donor–acceptor contacts, base-edge labels, cis/trans geometry proxies, stacking candidates, base-triplet candidates and G-quartet candidates.
- Advanced DNA geometry: source-separated Curves+-style spline groove widths/depths and 3DNA-style phosphate-reference groove measurements.
- Observed structural curvature from base-pair centreline geometry, plus sequence-directed intrinsic-curvature trajectory prediction using the published BMHT dinucleotide wedge model.
- Multi-model ensemble flexibility (aligned nucleotide RMSF and base-normal fluctuations) and an explicitly qualified harmonic effective-stiffness estimate from within-step ensemble covariance.
- Interactive 3D nucleotide/base-normal viewer, groove profiles, curvature/wedge plots, flexibility profiles and covariance heatmaps.
- Optional DSSR comparison using a user-provided JSON export or a locally installed `x3dna-dssr` executable. DSSR is not bundled.
- Bundled coordinate examples and regression tests.

## Mathematical parameter audit

A source-level audit of all current geometry implementations and registry entries is available in [`docs/MASTER_PARAMETER_AUDIT.md`](docs/MASTER_PARAMETER_AUDIT.md). It records the equations actually implemented by the 3DNA-style, Curves+-style and NUPARM-style engines, identifies engine-specific frame and sign conventions, and lists numerical, input-parsing and validation issues. The audit is deliberately separate from claims of native-program equivalence: those require reference runs against the corresponding native executables. In particular, NUPARM's non-orthogonal frame is preserved as a method-specific construction, and the current covariance-derived stiffness output remains provisional.

## Parameter registry and scientific scope

The registry covers all numerical result columns returned by the current Python engines across the six bundled duplex test structures checked in this build (1BNA, 355D, A-DNA fibre, Z-DNA fibre, 1TC3 protein-bound DNA and 1AOI nucleosome). It includes base-pair, base-step, local helical, groove, backbone and global descriptors. NUPARM base-local descriptors are kept distinct from conventional base-pair parameters. Intra-base internal ring geometry is recorded as planned and is not falsely represented as calculated.

Parameter names that look similar are not assumed to be mathematically equivalent. The `comparability` field distinguishes convention-sensitive and method-specific quantities. The registry is the source of truth for the UI and export metadata.

## Legacy-output compatibility

NASTr writes engine-specific tables retaining the current native column names and table organization, in CSV, TSV, JSON and Excel formats. The manifest documents the mapping. These are **legacy-oriented NASTr exports**, not byte-identical native 3DNA `.out`, Curves+ `.lis` or NUPARM `.prm` files. When native executables are configured, NASTr can optionally run them and save parsed native reference tables separately. Numerical compatibility must still be established by structure-specific benchmarking against those executables.

## Whole-structure interaction analysis and validation status

The generalized interaction module (`whole_structure_interactions.py`) reads all recognized nucleotide residues in the selected PDB/mmCIF coordinate model, including residues outside detected helices. A 3D spatial hash limits candidate residue pairs before atom-level donor/acceptor screening. Multiple interaction partners per nucleotide are retained.

The engine reports canonical-base donor/acceptor contact candidates, explicit D–H···A angles when an assignable explicit hydrogen is present, Watson–Crick/Hoogsteen/sugar-edge atom labels, cis-like/trans-like glycosidic geometry proxies, stacking candidates, two-partner base-triplet topology candidates and G-quartet candidates. The G-quartet screen requires four guanines, a four-cycle of G–G contact edges, Hoogsteen-relevant atom contacts, approximately parallel base normals and centroid coplanarity.

These are research candidates, not validated DSSR-equivalent assignments. The edge mapping is a first-pass canonical atom map, and cis/trans is a geometric proxy rather than a full Leontis–Westhof classification. Hydrogen positions are not generated; protonation/tautomer states, water-mediated interactions, ion coordination, complete modified-nucleotide chemistry and energy scoring are not modelled. The triplet and quartet screens require independent validation.

The application can compare NASTr residue-pair calls with a DSSR JSON export or a normalized reference CSV, and can invoke a locally installed `x3dna-dssr` executable. DSSR is not bundled. The JSON adapter currently expects common `pairs` / `nt1` / `nt2` fields. For edge and cis/trans benchmarking, use a normalized CSV with `residue_1`, `residue_2`, `edge_1`, `edge_2`, and optional `cis_trans_geometry` columns. Confirm residue identifier mapping against the installed DSSR version before interpreting precision, recall or F1. The included structures are smoke-test examples, not a statistically representative benchmark. No accuracy or equivalence claim is made. A publication-grade benchmark should use curated experimentally resolved DNA/RNA structures and report residue-mapped precision, recall and F1 separately for base pairs, edge classes, triples and G-quartets.

## Advanced DNA geometry, mechanics and dynamics

See [`docs/ADVANCED_DNA_GEOMETRY_MECHANICS_DYNAMICS.md`](docs/ADVANCED_DNA_GEOMETRY_MECHANICS_DYNAMICS.md) and [`CHANGELOG.md`](CHANGELOG.md) for mathematical definitions, units, coordinate conventions, assumptions, validation requirements and references. A single static structure supports groove geometry and observed curvature; sequence-intrinsic curvature is a separate empirical BMHT prediction. Dynamic flexibility and effective stiffness require a multi-model coordinate ensemble. These analyses are not inferred from one static model.

## Tests

Run:

```bash
python -m pytest -q
```

The current test suite includes the original structural smoke tests plus parameter-registry coverage, compatibility-export checks, sequence-aware self-comparison and interaction-graph checks.

## Deployment

Push this folder to GitHub, create a Streamlit Community Cloud app, and set `app.py` as the main file. Keep `requirements.txt` at the repository root. RCSB retrieval requires outbound internet access. Native program validation is optional and generally requires a local deployment with the corresponding executables and libraries configured.

## References

- Lu XJ, Olson WK. 3DNA: a software package for the analysis, rebuilding and visualization of three-dimensional nucleic acid structures. *Nucleic Acids Research* (2003). https://doi.org/10.1093/nar/gkg680
- Lu XJ, Olson WK. 3DNA: a versatile, integrated software system for the analysis, rebuilding and visualization of three-dimensional nucleic-acid structures. *Nature Protocols* (2008). https://doi.org/10.1038/nprot.2008.104
- Lavery R et al. Conformational analysis of nucleic acids revisited: Curves+. *Nucleic Acids Research* (2009). https://doi.org/10.1093/nar/gkp608
- Bansal M, Bhattacharyya D, Ravi B. NUPARM and NUCGEN: software for analysis and generation of sequence dependent nucleic acid structures. *CABIOS* (1995). https://doi.org/10.1093/bioinformatics/11.3.281



### Mathematical frame kernel (0.5.0-alpha)

The geometry core now exposes validated `Frame3D`, native-preserving `NUPARMFrame`, `RigidTransform`, and SO(3) exponential/logarithm operations in `nustruct_core.frames`. Duplex exports include per-engine reference-frame matrices and adjacent rigid transforms where the frames satisfy SO(3). NUPARM native axes are exported verbatim with diagnostics and are not silently orthogonalised. See `docs/MASTER_PARAMETER_AUDIT.md`, Section 12, for conventions and limitations.


### Reference-frame reconstruction and visualization (0.6.0-alpha)

The Results workspace now includes an engine-specific base-pair reference-frame explorer. It displays the exported base-pair frame origins and x/y/z axes, selected frame matrices, adjacent-frame homogeneous transformations, and the corresponding engine-specific base-pair and following-step parameter rows. NUPARM native axes are displayed without orthogonalisation; transformations are emitted only for valid SO(3) frames. See `docs/PHASE3_REFERENCE_FRAME_RECONSTRUCTION.md` for conventions and limitations.

## Molecular graphics and visualization stack

NASTr uses a deliberately layered visualization architecture:

- **Matplotlib** for publication-oriented 2D/3D scientific figures and raster/vector export.
- **Plotly** for browser-interactive analytical plots and the default interactive atomistic coordinate view.
- **PyVista** for mesh-based molecular rendering and high-quality scene composition.
- **VTK** as the scientific rendering and geometry foundation; a direct VTK off-screen renderer is available when PyVista is not installed.
- **RDKit** for chemical-component and small-molecule 2D depiction from SMILES or RDKit molecule objects. It is not used to infer nucleic-acid structural parameters.
- **svgwrite** for editable vector coordinate-frame and geometry illustrations.

Install the optional molecular graphics dependencies with:

```bash
pip install -r requirements-visualization.txt
```

Matplotlib and Plotly are already included in the core requirements. PyVista/VTK, RDKit, svgwrite and SciPy are grouped in the optional visualization requirements so a lightweight analysis installation remains possible.

**Bond-connectivity qualification:** when explicit chemical connectivity is not available from the input, the current atomistic viewer can display distance/radius-inferred candidate bonds. These are visualization aids only, not validated chemical bond assignments. Do not use them for hydrogen-bond, ligand-binding, or mechanistic interpretation. Future releases should prioritize PDB/mmCIF chemical-component and explicit connectivity records.


### Molecular graphics (0.9.0-alpha)

The atomistic viewer now supports PDB CONECT connectivity, conservative standard nucleotide/protein connectivity templates, canonical nucleobase ring overlays, and selected-residue highlighting. Unknown ligand bonds are not guessed by this chemically aware path. Full mmCIF struct_conn/CCD bond-order support remains planned.


### Molecular connectivity update (0.9.0-alpha)

- Added mmCIF `_struct_conn` parsing for supported covalent connection types.
- Added embedded `_chem_comp_bond` parsing with deposited bond-order labels.
- Retained connectivity provenance in the molecular graphics bond metadata.
- Restricted canonical nucleotide templates to recognized residue names; unknown modified nucleotides are not assigned canonical base connectivity by guesswork.
- Added synthetic mmCIF connectivity and modified-nucleotide regression tests.
- External CCD lookup, bond-order-aware rendering, and complete modified-residue template coverage remain future work.


### DNA-specific molecular representations (0.10.0-alpha)

The advanced workspace now includes a DNA-aware Plotly molecular view with canonical base-ring plane fitting, base-normal overlays, atom markers, chemically sourced/template-based connectivity, and P/C1′ backbone traces. Base-plane fitting uses least-squares SVD and reports the plane RMS and validity status. An optional donor–acceptor overlay reports short canonical heavy-atom distance candidates. These contacts are explicitly **not validated hydrogen bonds** because protonation/tautomer states and full donor–hydrogen–acceptor geometry are not established by this overlay. The equations, thresholds, interpretation and limitations are documented in `docs/PHASE7_DNA_SPECIFIC_MOLECULAR_REPRESENTATIONS.md`.


### Interactive molecular selection (0.11.0-alpha)

The advanced workspace uses the DNA-aware Plotly molecular representation as its primary molecular inspection surface. In Streamlit versions that support Plotly selection events, click an atom to inspect its nucleotide identity, atomic coordinates, fitted base-plane diagnostics and associated donor–acceptor distance candidates. Selection payloads preserve chain, residue number, insertion code through the residue label, residue index and atom name. This release establishes the atom-to-residue inspection link; complete atom-click-to-every-engine-parameter navigation requires validated residue/base-pair correspondence for each engine and is not claimed as complete.


### Residue-to-base-pair correspondence (0.12.0-alpha)

The molecular selection workspace now maps a selected nucleotide to detected base-pair levels using chain, residue number, insertion code and residue name. Where an engine reports data, the selected site exposes engine-native base-pair parameters and adjacent step/helical/groove values. Curves+ half-integer groove levels and each engine's native conventions are retained. Unpaired residues are not assigned inferred base-pair parameters. See `docs/PHASE9_RESIDUE_BASEPAIR_CORRESPONDENCE.md`.
