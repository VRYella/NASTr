# NASTr changelog

## 0.4.0-alpha — 2026-12-23

### Added
- Source-separated groove geometry reporting, retaining Curves+-style spline-derived widths/depths and 3DNA-style phosphate-reference widths/refinements.
- Observed structural curvature from ordered base-pair midpoint coordinates.
- Sequence-directed intrinsic-curvature trajectory prediction using the published BMHT dinucleotide roll/tilt/twist wedge model, with explicit complementary-step handling and rotation convention.
- Multi-model coordinate ensemble analysis: Kabsch-aligned C1′ RMSF and base-normal angular fluctuations.
- Effective harmonic stiffness estimation from within-step ensemble covariance, including full covariance and stiffness matrices, diagonal summaries, temperature and limitations.
- Interactive 3D DNA backbone/base-centre/base-normal visualization, with optional RMSF colouring.
- High-resolution interactive groove, curvature, sequence-wedge, predicted-path, flexibility and covariance/stiffness visualizations.
- Advanced-analysis CSV exports and a mathematical specification covering equations, units, assumptions and validation requirements.

### Scientific qualifications
- Dynamic flexibility and effective stiffness are unavailable for single-model coordinate files.
- Ensemble stiffness is a harmonic covariance approximation, not a force-field-derived material constant.
- Sequence-intrinsic curvature is a model prediction, not observed structural curvature; the BMHT model is empirical and model-specific.
- Native Curves+ and 3DNA groove definitions are kept distinct.

### Validation
- Automated tests: 21 passed.
- Plotly generation smoke tests passed for the 3D structure, groove profile, observed curvature, sequence wedge profile and predicted path.
- Streamlit is specified in `requirements.txt` but was not installed in the build environment; a live Streamlit browser test was therefore not performed.

### Mathematical audit addendum
- Added `docs/MASTER_PARAMETER_AUDIT.md`, a source-level audit of the current 3DNA-style, Curves+-style and NUPARM-style equations, frame definitions, parameter meanings, known numerical risks, registry inconsistencies and validation requirements.
- Clarified that similarly named values are not automatically equivalent across engines and that NUPARM's frame is intentionally non-orthogonal.
- Flagged the duplicated Curves+ D12 registry entry and the mixed-unit ensemble stiffness estimate for correction in a subsequent implementation stage.
- No numerical algorithm was changed in this audit-only update.


## 0.5.0-alpha — mathematical frame kernel

- Added validated `Frame3D` and `RigidTransform` types with explicit column-axis/local-to-lab conventions.
- Added SO(3) exponential and logarithm maps, including small-angle and near-180-degree numerical handling.
- Added `NUPARMFrame` to preserve native potentially non-orthogonal axes without silent orthogonalisation.
- Added frame validity diagnostics and safe zero-vector detection primitives.
- Added per-engine reference-frame and adjacent-transform CSV exports for duplex analyses.
- Added mathematical invariance and degeneracy tests.
- Numerical DNA parameter algorithms remain unchanged pending engine-specific validation.


## 0.6.0-alpha — reference-frame reconstruction and visualization

- Added an interactive 3D reference-frame explorer for 3DNA, Curves+, and NUPARM base-pair frames.
- Added selected frame matrix/origin inspection and adjacent homogeneous transformation inspection.
- Linked selected frame levels to engine-specific base-pair and following-step parameter tables.
- Preserved NUPARM native axes verbatim; no orthogonalisation or SO(3) projection is performed for display.
- Added a mathematical specification of the frame mapping and transformation direction.
- Added viewer tests and an integrated 1BNA pipeline smoke test.
- Clarified that the viewer is an analytical frame inspector, not yet a full atomistic ChimeraX/PyMOL-class molecular graphics environment.

## 0.7.0-alpha — Molecular graphics stack

- Added `nustruct_core/molecular_graphics.py` with atom extraction, element-aware Plotly atomistic rendering, optional PyVista scene construction and a direct VTK off-screen renderer.
- Added Matplotlib publication-profile helper, RDKit 2D ligand/chemical-component SVG depiction, and svgwrite reference-frame illustration export.
- Integrated atomistic molecular graphics, backend selection, ligand depiction and editable reference-frame SVG download into the advanced Streamlit workspace.
- Added `requirements-visualization.txt` for optional PyVista, VTK, RDKit, svgwrite and SciPy dependencies.
- Added explicit warnings that distance/radius-inferred candidate bonds are visualization-only and not authoritative chemical connectivity.
- Added molecular-graphics regression tests.

## 0.8.0-alpha — chemically aware molecular graphics
- Added PDB CONECT serial-to-atom mapping for explicit covalent connectivity.
- Added conservative standard nucleotide and protein backbone bond templates,
  including sequential phosphodiester and peptide links.
- Added canonical nucleobase ring connectivity overlays and residue highlighting
  in the interactive atomistic viewer.
- Exposed bond provenance and ring-edge counts in viewer metadata.
- Kept generic distance/radius bond inference separate as a clearly labelled
  fallback; unknown ligand connectivity is not silently inferred.
- Added tests for connectivity provenance, ring templates and viewer metadata.


## 0.9.0-alpha — mmCIF chemical connectivity

- Added mmCIF `_struct_conn` extraction for covalent, disulfide and modified-residue covalent links.
- Added embedded `_chem_comp_bond` parsing and preservation of deposited bond-order labels.
- Added connectivity provenance for mmCIF links.
- Tightened canonical nucleotide template assignment to avoid treating unknown modified residues as uracil.
- Updated the UI connectivity caption and added mmCIF regression coverage.
- No external Chemical Component Dictionary network lookup is performed.


## 0.10.0-alpha — DNA-specific molecular representations

- Added canonical nucleotide ring-plane fitting using least-squares SVD, with plane RMS and degeneracy diagnostics.
- Added DNA-specific Plotly overlays for fitted base planes, base normals, atom markers, covalent connectivity and phosphate/C1′ backbone traces.
- Added conservative canonical donor–acceptor distance candidate screening with configurable cutoff and explicit qualification that these are not validated hydrogen bonds.
- Integrated DNA-specific representation controls and downloadable base-plane/contact tables into the advanced Streamlit workspace.
- Added 1BNA regression tests for plane fitting, donor–acceptor candidates and integrated viewer traces.
- Existing geometry-engine numerical parameter calculations remain unchanged.


## 0.11.0-alpha — Interactive molecular selection

- Promoted the DNA-aware Plotly molecular view to the primary molecular inspection surface in the advanced workspace.
- Added stable per-atom custom selection payloads (residue identity, atom name, chain, residue number and residue index).
- Added Streamlit Plotly point-selection handling and a selected-nucleotide inspector showing atomic coordinates, fitted base-plane diagnostics and associated donor–acceptor distance candidates.
- Added pure selection parsing and residue-inspection helpers with regression tests.
- Selection is an inspection link, not a claim that every engine parameter is already atom-click-addressable: base-pair and step parameter tables remain indexed by their engine-exported frame levels until explicit residue-to-frame correspondence is validated.


## 0.12.0-alpha — Residue-to-base-pair correspondence

- Added identity-based residue-to-base-pair correspondence using chain, author residue number, insertion code and residue name.
- Connected selected nucleotide residues to detected base-pair levels and engine-native base-pair, adjacent-step, helical, groove and Curves+ axis rows.
- Preserved 3DNA, Curves+ and NUPARM native indexing and parameter definitions; Curves+ half-integer groove levels remain unmodified.
- Unpaired or unresolved residues are explicitly left without base-pair parameter assignments.
- Added correspondence tests and phase documentation.


## 1.0.1-studio — 2026-12-29

- Auto-detected bundled official Curves+ `standard_b.lib` in `nustruct_core/curves.py` `find_curves_library()`.
- Upgraded `compatibility.py` uploaded-file parsers (`.out`, `.PRM`, `.lis`) to reuse `nustruct_core/native.py`.
- Added `X3DNA .out` upload option and active Curves+ library indicator in `ui.py`.
- Replaced `examples/nbdcircle.JPG` with `examples/nastr_parameter_circle.png` (300 DPI) and `.svg`, plus interactive Plotly Sunburst toggle.
- Verified G/I-quartet detection (`1KF1.cif`: 3 G-quartets; `fiber_polyI_quadruplex.pdb`: 10 I-quartets).
