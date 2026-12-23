# NASTr master mathematical parameter audit

**Audit target:** NASTr 0.4.0-alpha source tree  
**Scope:** `nustruct_core/geometry.py`, `structure.py`, `x3dna.py`, `curves.py`, `nuparm.py`, `advanced_dna_analysis.py`, and `parameter_registry.py`  
**Purpose:** establish what the current implementation actually calculates, identify ambiguities and numerical risks, and define the work required before the values are presented as fully specified structural measurements.

> This is a source-code audit, not a claim of numerical equivalence to the native 3DNA, Curves+ or NUPARM executables. Where a formula below is written from the current Python implementation, it describes that implementation. Native-program equivalence still requires benchmark structures and native output comparisons.

## 1. Audit outcome

The package contains 66 registry entries. The current source has three distinct frame-construction strategies:

1. **3DNA-style:** least-squares fitting of standard base coordinates to observed ring atoms, followed by strand orientation handling and CEHS-style base-pair/base-step parameter extraction.
2. **Curves+-style:** Tsukuba base frames derived from C1′, glycosidic N and ring reference atoms, with optional standard-base fitting; relative transformations are represented by a half-rotation mid-frame and a rotation vector.
3. **NUPARM-style:** ring-normal and glycosidic-atom-derived base-pair axes, followed by the WEGDM/SLIDCAL-style formulas. The NUPARM frame is deliberately not fully orthogonalised.

Consequently, similarly named values are not automatically equivalent. The registry's `convention_sensitive` and `method_specific` labels are directionally correct, but they are not enough to establish a comparison protocol. Each engine needs a complete, versioned definition record.

### Severity summary

| Priority | Finding | Consequence | Required action |
|---|---|---|---|
| Critical | Frame definitions and frame handedness are not exposed alongside values | A parameter can be interpreted in the wrong coordinate convention | Export per-residue/per-step frame metadata and mathematical convention IDs |
| Critical | NUPARM frame is non-orthogonal by design | Rigid-body matrix operations cannot be applied to it as if it were an SO(3) rotation frame | Preserve native NUPARM equations; validate frame dot products and label the frame as non-orthogonal |
| High | Registry descriptions are verbal summaries, not complete definitions | Users cannot reproduce individual values from documentation | Add equation, atom set, frame, sign, validity, and provenance fields |
| High | Curves+ and 3DNA groove quantities use different constructions | Cross-engine comparison can be misleading | Keep method-specific output families and exact correction parameters |
| High | Advanced stiffness mixes Å and degrees | Matrix entries have mixed units and physical interpretation is limited | Convert angular coordinates to radians and define a consistent generalized coordinate model before reporting stiffness |
| High | Several numerical degeneracies have no explicit status/diagnostic output | Undefined geometry may silently become zero, NaN, or unstable values | Add explicit validity masks and condition diagnostics |
| Medium | Structural input parser has limited alternate-location and identifier handling | Some structures may be represented incompletely or ambiguously | Improve model, altloc, insertion-code, chain and atom provenance handling |
| Medium | Curves+ spline and global-axis smoothing options are partly implicit | Reproducibility depends on defaults hidden in code | Expose and export all relevant settings |

## 2. Shared mathematical primitives

### 2.1 Coordinate and vector conventions

The code stores coordinates as Cartesian 3-vectors in Å. A frame is generally represented as a 3 × 3 matrix whose columns are local x, y and z axes expressed in laboratory coordinates. For an orthonormal right-handed frame `R`, a local vector `v_local` maps to laboratory coordinates as:

\[
\mathbf v_{lab}=\mathbf R\mathbf v_{local},\qquad
\mathbf v_{local}=\mathbf R^T\mathbf v_{lab}.
\]

This relation is valid only when `R^T R = I` and `det(R)=+1`. NUPARM's base-pair frame does not guarantee the first condition because its Y axis is not re-orthogonalised to Z. NASTr must not pass that frame to an SO(3)-only operation without a documented conversion.

The shared `unit(v)` function returns a zero vector for a vector with norm below `EPS=1e-7`. This is convenient computationally but can conceal undefined geometry. New parameter routines should return a value plus a validity/status code, rather than treating a zero vector as a meaningful direction.

### 2.2 Signed angle

The shared signed-angle operation first projects both vectors into the plane perpendicular to a reference axis `n`:

\[
\mathbf a_\perp=\frac{\mathbf a-(\mathbf a\cdot\hat{\mathbf n})\hat{\mathbf n}}
 {\|\mathbf a-(\mathbf a\cdot\hat{\mathbf n})\hat{\mathbf n}\|},
\]

and similarly for `b`. Its magnitude is the arccosine of the projected dot product. Its sign is positive when `(a_perp × b_perp) · n` is positive. The implementation returns degrees. Undefined projections currently collapse to a zero vector through `unit`; a robust replacement must mark such cases invalid.

### 2.3 Kabsch fitting

For standard reference coordinates `P` and observed coordinates `Q`, the implementation computes the least-squares rigid transform:

\[
\min_{R,t}\sum_i\|R\mathbf p_i+t-\mathbf q_i\|^2,
\quad R^TR=I,\quad\det(R)=+1.
\]

The SVD solution is used with a determinant correction to prevent reflection. The returned translation is the laboratory position of the fitted reference origin. The current structure layer records fit RMSD but does not expose a complete atom-by-atom fit mask or a fit-quality warning threshold.

## 3. 3DNA-style geometry: exact implemented construction

### 3.1 Base reference frame

`structure.nucleotides()` fits the canonical standard base ring atoms to observed residue ring atoms. Purine and pyrimidine ring atom lists are different. The fit uses the available listed atoms; the current residue-recognition threshold is at least eight purine ring atoms or all six pyrimidine ring atoms.

The frame columns are the fitted standard x, y and z axes, and the fitted translation is the origin. The fit is performed independently for each nucleotide. The implementation does not currently export the atom list used in each fit as part of the result tables.

**Required additions:** fit atom names, fit RMSD, standard-base library/version, determinant/orthogonality checks, missing ring atom flags and modified-base fallback provenance.

### 3.2 Strand orientation and base-pair frame

`x3dna.base_frames()` reverses the strand-II y and z axes when the two fitted base z axes oppose one another. It also applies a 180° y-axis flip to all frames when the helix is consistently listed opposite to the direction of advance. These are not cosmetic changes: they establish the direction and handedness used by the subsequent parameter calculations.

For two oriented base frames `(R1,o1)` and `(R2,o2)`, `bpstep_par()` constructs a half-rotation middle frame. Let:

\[
\hat{\mathbf z}_1=R_1[:,2],\quad
\hat{\mathbf z}_2=R_2[:,2],\quad
\mathbf h=\hat{\mathbf z}_1\times\hat{\mathbf z}_2,
\]

\[
\theta=\cos^{-1}(\hat{\mathbf z}_1\cdot\hat{\mathbf z}_2).
\]

The two frames are rotated by `+θ/2` and `−θ/2` about the hinge direction to obtain the half-rotation frames. A special fallback hinge is used when the z axes are parallel or antiparallel. The twist is the signed angle between the resulting y axes about the middle z axis. The middle y axis is the normalised sum of the projected y directions, and the middle x axis is `y_mid × z_mid`.

The middle origin and translation are:

\[
\mathbf o_m=(\mathbf o_1+\mathbf o_2)/2,\qquad
\mathbf d=\mathbf o_2-\mathbf o_1,
\]

\[
(\mathrm{Shift},\mathrm{Slide},\mathrm{Rise})^T=R_m^T\mathbf d.
\]

The tilt/roll split is based on the azimuth `φ` of the hinge in the middle frame:

\[
\mathrm{Roll}=\theta\cos\phi,\qquad
\mathrm{Tilt}=\theta\sin\phi.
\]

This is the actual code path used for both base-pair and base-pair-step parameter extraction. The semantic distinction comes from which two frames are supplied: two strand frames within one pair, or two successive base-pair middle frames.

**Audit notes:**
- `angle_deg()` returns an unsigned angle in `[0,180]`; sign is introduced later by the hinge azimuth and signed twist calculation.
- The parallel/antiparallel fallback is a special case and needs dedicated tests for exact 0°, exact 180° and near-degenerate values.
- The output does not currently retain the middle frame `R_m` in the exported parameter table, although it is returned internally.
- The code's local axes and signs must be validated against native 3DNA for noncanonical, reversed, parallel and distorted helices, not just ideal B-DNA.

### 3.3 Local helical parameters

`helical_par()` derives a local helical axis from the change in the x and y frame axes:

\[
\mathbf a=(\mathbf x_2-\mathbf x_1)\times(\mathbf y_2-\mathbf y_1).
\]

It normalises this vector (with a z-axis fallback for near-zero norm), aligns each base-pair frame to this axis, computes helical twist from the aligned y axes, and projects the origin displacement onto the axis for helical rise. Inclination and tip are obtained by decomposing the angle between the local base-pair z axis and the helical axis. X/Y displacement is calculated from the perpendicular component and a screw-like geometric construction.

**Required additions:** expose axis direction, axis point, axis degeneracy status, local frame and the exact branch taken for near-zero helical twist. The current hard-coded `0.05°` branch threshold must be a named parameter in the run metadata.

### 3.4 3DNA-style groove widths

The groove routine uses phosphate atoms indexed along the paired levels. It calculates the minor- and major-groove phosphate separation using different index patterns. The refined values use the orientation of neighbouring phosphate vectors and a sine projection. The code returns four columns: `minor_PP`, `minor_refined`, `major_PP`, and `major_refined`.

The implementation currently describes the refined correction as subtracting 5.8 Å from the raw P–P width. This should be reported as the implemented fixed correction, not described as a universally valid physical surface-to-surface width. The precise interpretation depends on the original 3DNA convention and the phosphate reference geometry.

**Required additions:** export the phosphate atom identifiers used for each width, the vector pair, projection angle, raw distance and correction separately. Add missing-atom and terminal-window validity reasons.

## 4. Curves+-style geometry: exact implemented construction

### 4.1 Tsukuba base frame

The implementation uses the fitted or observed C1′, glycosidic N and C4/C2 coordinates. Define:

\[
\mathbf b_N=\mathrm{unit}[(\mathbf N-\mathbf C1')\times(\mathbf C-\mathbf N)],
\]

with its sign oriented to agree with the fitted 3DNA standard base z axis. Let `v=unit(C1′−N)`. The frame construction is:

\[
\mathbf b_R=\mathbf N+d\,\mathrm{Rot}(\mathbf b_N,\tau_1)\mathbf v,
\]

\[
\mathbf b_L=\mathrm{Rot}(\mathbf b_N,\tau_2)\mathbf v,
\quad \mathbf b_D=\mathbf b_L\times\mathbf b_N,
\]

where the current constants are `d=4.702 Å`, `τ1=141.47°` and `τ2=−54.41°`. The frame columns are `(bD,bL,bN)` and the origin is `bR`.

The fitting atom lists differ for purines and pyrimidines. When a genuine Curves+ standard library is loaded, the library's standard base coordinates are used. Otherwise the code uses 3DNA standard-base coordinates fitted over Curves+-style fit atoms. This fallback is not identical to using the Curves+ library and must be disclosed in every result.

### 4.2 Relative transformation and six parameters

For two frames, the code calculates:

\[
R_{lab}=F_2F_1^T.
\]

The axis-angle decomposition returns a unit axis `U` and angle `θ` in `[0,180]`. The half-rotation frame is:

\[
F_m=\mathrm{Rot}(U,\theta/2)F_1,
\quad o_m=(o_1+o_2)/2.
\]

Translation and rotation-vector components are:

\[
\mathbf t_m=F_m^T(o_2-o_1),
\quad \boldsymbol\omega_m=\theta F_m^TU.
\]

The first three components are the translations; the latter three are the rotation-vector components. The same routine is used for intra-base-pair, inter-base-pair and axis-frame transformations, but the input frame pair and the meaning of the resulting components differ.

**Important distinction:** this is a rotation-vector representation, not an Euler-angle decomposition into independent roll, tilt and twist rotations. It should not be described as such in the UI. The component values depend on the chosen mid-frame.

### 4.3 Helical axis and axis parameters

The axis routine estimates screw axes between successive strand reference frames, projects them to base-pair levels, averages the directions and points, and smooths them using a finite weighted window (`nsmooth=4` by default). It then constructs axis frames from the dyad and local axis.

The reported `Xdisp`, `Ydisp`, `Inclin`, `Tip` and `Ax-bend` therefore depend on:
- strand layout and strand direction flags;
- reference-frame fitting mode and library;
- screw-axis estimates;
- smoothing window and weights;
- step inversion decisions.

The current axis-bend value is the unsigned angle between adjacent smoothed axis directions. It is not a signed curvature and is not directly comparable to the base-pair-centreline curvature in `advanced_dna_analysis.py`.

**Required additions:** export per-level axis direction and point, unsmoothed estimates, smoothing weights, inversion flags and a definition ID for each axis parameter.

### 4.4 Curves+-style groove widths and depths

The backbone spline is a cubic Hermite interpolation through phosphate coordinates. Tangents are estimated from circles through three consecutive phosphate positions. The code samples each spline at `nbac=10` subdivisions per nucleotide interval and calculates inter-backbone distances. Local minima are searched along anti-diagonals in a window controlled by `kwid=100`.

For each selected minimum, the code reports:

\[
W_{12}=w-2w_{back},\qquad D_{12}=r_d-w_{base},
\]

and the analogous `W21`, `D21` values. Defaults are `wback=2.9 Å` and `wbase=3.5 Å`. Here `w` is the minimum spline-to-spline distance, and `r_d` is the distance from the selected inter-backbone midpoint to the local axis/dyad reference point defined in the routine.

The two groove labels are assigned by the sign of a projection relative to a reference direction. They are not simply “minor” and “major” in every multi-strand context. For duplexes, W12/D12 and W21/D21 are conventionally assigned to the two grooves, but their labels should be mapped to minor/major only after confirming strand orientation and output convention.

**Current registry issue:** `groove_depth_advanced` duplicates the Curves+ `D12` mapping and is not a distinct depth calculation. It should be deprecated or renamed; it must not appear as an additional independent measurement.

### 4.5 Backbone torsions and sugar pseudorotation

The torsions are four-atom dihedrals. The current atom quartets are:

| Torsion | Atom quartet |
|---|---|
| α | O3′(previous)–P–O5′–C5′ |
| β | P–O5′–C5′–C4′ |
| γ | O5′–C5′–C4′–C3′ |
| δ | C5′–C4′–C3′–O3′ |
| ε | C4′–C3′–O3′–P(next) |
| ζ | C3′–O3′–P(next)–O5′(next) |
| χ | O4′–C1′–N9–C4 (purine) or O4′–C1′–N1–C2 (pyrimidine) |

The current dihedral formula is an `atan2` expression and reports degrees. The implementation uses `bondmax=2.5 Å` to reject implausible backbone connections for α/β/γ/δ/ε/ζ; χ is checked for atom presence but not against the same bond-length condition. This difference should be explicit.

Sugar pseudorotation uses the five endocyclic torsions in the order C1′–C2′–C3′–C4′, C2′–C3′–C4′–O4′, C3′–C4′–O4′–C1′, C4′–O4′–C1′–C2′ and O4′–C1′–C2′–C3′. The current Fourier coefficients are:

\[
a=\frac{2}{5}\sum_{j=0}^{4}\nu_j\cos(144^\circ j),
\quad
b=-\frac{2}{5}\sum_{j=0}^{4}\nu_j\sin(144^\circ j),
\]

\[
P=\operatorname{atan2}(b,a),\qquad \tau_m=\sqrt{a^2+b^2}.
\]

The code implements the phase using arccos plus the sign of `b`, and assigns a ten-class label by 36° phase bins. The audit should verify the exact phase origin and class labels against the chosen Curves+ convention before publishing the labels as universal sugar-pucker names.

## 5. NUPARM-style geometry: exact implemented construction

### 5.1 Ring normal and base-pair frame

The ring normal is obtained by summing oriented cross products over triples of ring atoms, then normalising the sum. Each base normal is oriented along the C1′(strand-I) advance vector. The base-pair axes are then:

\[
Z=\mathrm{unit}(n_1+n_2),\quad
Y=\mathrm{unit}(C_{68,1}-C_{68,2}),
\]

\[
X=\mathrm{unit}(Y\times Z),\quad
O=(C_{68,1}+C_{68,2})/2.
\]

`C68` means C8 for a purine and C6 for a pyrimidine. The implementation intentionally does not replace Y by its component perpendicular to Z. Thus X is perpendicular to Y and Z, but Y and Z need not be perpendicular. This is a method-specific frame and is not a conventional orthonormal rotation matrix.

### 5.2 NUPARM local step parameters

For two base-pair frames, the code calculates:

\[
Z_m=\mathrm{unit}[(X_1+X_2)\times(Y_1+Y_2)],
\]

\[
X_m=\mathrm{unit}(X_1+X_2),\quad
Y_m=\mathrm{unit}(Y_1+Y_2),\quad
\mathbf b=O_2-O_1.
\]

The implemented angular parameters are:

\[
\mathrm{Tilt}=2\sin^{-1}(-Y_1\cdot Z_m),
\quad
\mathrm{Roll}=2\sin^{-1}(X_1\cdot Z_m).
\]

Twist is calculated from the signed angle between `X1 × Zm` and `X2 × Zm` about `Zm`. The translations are:

\[
\mathrm{Shift}=X_m\cdot\mathbf b,\quad
\mathrm{Slide}=Y_m\cdot\mathbf b,\quad
\mathrm{Rise}=Z_m\cdot\mathbf b.
\]

These equations are not the same decomposition as the 3DNA CEHS midpoint-frame construction or the Curves+ rotation-vector construction. Their output labels should retain an engine-specific method prefix in comparison tables.

### 5.3 NUPARM helical parameters

The local helical axis is constructed from:

\[
Z_h=\mathrm{unit}[(X_1-X_2)\times(Y_1-Y_2)],
\]

with its sign chosen to agree with `Z1+Z2`. The code derives projected y directions from `X_i × Z_h`, calculates helical twist as their signed angle about `Z_h`, and calculates inclination and tip using arcsines of the corresponding frame-axis projections. The axial rise is:

\[
dz=(O_2-O_1)\cdot Z_h.
\]

The `dx` and `dy` outputs are calculated through the NUPARM SLIDCAL matrix inversion. They are not direct Cartesian x/y projections and should not be described as such.

**Numerical risk:** the SLIDCAL matrix can become singular or ill-conditioned for particular twist/inclination/tip combinations. The current code catches exact inversion failure but does not report the condition number or distinguish an ill-conditioned result from a stable one.

### 5.4 NUPARM intra-pair descriptors

- Propeller and Buckle are signed projected angles between the two base normals, with different projection axes.
- OpenAn is the angle between the C1′−C8/C6 vectors after projection perpendicular to Z.
- Lambda1 and Lambda2 are glycosidic-vector angles relative to the inter-C1′ vector.
- C1′–C1′ and C8–C6 are Euclidean distances.

These are not one-to-one replacements for 3DNA Opening, Shear, Stretch or Stagger. In particular, OpenAn should not be renamed “Opening” without a separate equivalence analysis.

### 5.5 Base-local descriptors and Cup

The base-local frame is constructed from a Watson–Crick edge atom direction and a ring normal. `wegdmbs()` calculates the base-centred Buckle/Open/Propel/Stagger/Shear/Stretch values. Cup is calculated as the difference between successive base-local Buckle values:

\[
\mathrm{Cup}_i=\mathrm{Buckle}_{i+1}-\mathrm{Buckle}_i.
\]

This definition should be stated explicitly in the registry. Cup is a finite difference of base-local buckle values, not an independent direct measurement of a single base-pair step rotation.

## 6. Advanced analysis audit

### 6.1 Observed structural curvature

The current curvature is calculated from the base-pair midpoint trace, not from a Curves+ or 3DNA helical axis. For consecutive chord vectors `a_i` and `b_i` and turning angle `φ_i`, the implemented estimator is:

\[
\kappa_i=\frac{2\sin(\phi_i/2)}{(\|a_i\|+\|b_i\|)/2}.
\]

This is a discrete centreline curvature estimate. It should be labelled `base_pair_midpoint_curvature` and should not be combined with Curves+ `Ax-bend` or a fitted-axis curvature without resampling and a stated estimator.

### 6.2 BMHT sequence-directed curvature

The implementation uses a 10-representative dinucleotide table and reverse-complement handling. It propagates a frame using the selected composition:

\[
R_{i+1}=R_iR_z(\mathrm{Twist}_i)R_x(\mathrm{Roll}_i)R_y(\mathrm{Tilt}_i).
\]

It then propagates the centreline by a fixed rise along the updated z axis. This rotation order is an implementation choice that must be validated against the original BMHT convention or an independent reference implementation. It is not sufficient to state that the code “implements BMHT” without identifying this convention.

### 6.3 Ensemble RMSF and base-normal fluctuation

The current implementation aligns coordinate models using common nucleotide C1′ anchors, then calculates per-anchor RMSF. This is a positional ensemble dispersion, not automatically a time-resolved dynamical fluctuation. NMR models and MD snapshots have different statistical meanings.

Base-normal angular fluctuation must be documented with its exact reference-normal and angular wrapping convention. The number of models, common anchors, missingness, alignment RMSD and model-selection policy should accompany every result.

### 6.4 Effective stiffness

The present implementation pools within-step residuals across coordinate models and uses:

\[
K\approx k_BT(C+\lambda I)^{-1}.
\]

The generalized coordinate vector currently mixes translations in Å and rotations in degrees. This means the matrix entries carry mixed units and cannot be presented as a conventional, unit-consistent stiffness matrix. Before further use:

1. Convert all angular coordinates to radians before covariance estimation.
2. State whether the energy expansion is `ΔU = 1/2 ΔqᵀKΔq` and define the exact generalized coordinates.
3. Report covariance eigenvalues, condition number, ridge parameter and sensitivity to regularisation.
4. Do not pool correlated base-pair steps as independent observations without accounting for correlation.
5. Distinguish NMR ensemble dispersion from equilibrium MD covariance.
6. Validate recovery on synthetic Gaussian ensembles with known covariance.

Until then, rename this output to **regularised ensemble covariance-derived stiffness proxy** and keep the physical interpretation explicitly provisional.

## 7. Registry-level issues

The registry currently provides 66 entries. The following corrections are required:

1. `groove_depth_advanced` duplicates `Curves+: groove.D12`; it is not a separate parameter and should be removed or renamed as an alias.
2. `h_rise` combines 3DNA `h-Rise`, Curves+ `h-Rise` and NUPARM `dz`. Their constructions differ; a single unified field should not be used for direct pooled comparisons.
3. `h_twist` combines values from three different local-axis/frame algorithms. It must retain source-specific fields and only expose a comparison after a validation profile passes.
4. `h_inclination`, `h_tip`, `h_xdisp` and `h_ydisp` are similarly method-dependent and need per-engine definitions.
5. `nu_openan` must remain distinct from `bp_opening`.
6. `nu_bl_*` descriptors must be clearly distinguished from conventional base-pair parameters.
7. `global_curvature` should identify the base-pair midpoint estimator in its ID and metadata.
8. `intrinsic_curvature_bmht` should specify that it is a model-derived path curvature, with the rotation composition and rise setting in result metadata.
9. `effective_stiffness` should not be described as a physical stiffness until the unit and sampling issues above are resolved.
10. The registry needs `definition_id`, `equation`, `atom_definition`, `frame_definition`, `sign_convention`, `validity_conditions`, `limitations`, `source_reference`, `implementation_version` and `validation_status` fields.

## 8. Input and numerical robustness findings

### 8.1 PDB/mmCIF parsing

The in-house parser is intentionally lightweight. The PDB reader stores a one-character chain ID and integer residue sequence number. The mmCIF reader prefers author identifiers and reads atom-site loop rows. Both retain the first encountered accepted alternate location among blank/A/1 using `setdefault`.

Before the viewer is built, the structure layer should preserve:
- full chain/asym identifiers;
- author and label residue identifiers separately;
- insertion codes and residue sequence strings;
- alternate-location ID and occupancy;
- element, formal charge, record type and atom serial/ID;
- model number and source-file provenance;
- bond connectivity when available or a documented inferred-bond model.

The current parser does not provide a complete chemistry model and should not be used as the sole source for protonation, ligand valence, bond-order or hydrogen-bond assignment.

### 8.2 Degenerate geometry

A common validity contract should distinguish:
- valid numeric value;
- missing required atom;
- degenerate vector or plane;
- singular/ill-conditioned transform;
- terminal position with no neighbouring residue;
- unsupported residue chemistry;
- frame orientation ambiguity;
- model/chain mapping ambiguity.

NaN alone is not a sufficient diagnostic. Zero should never be substituted for an undefined angle or direction.

## 9. Required validation suite

The current 21 tests are regression/smoke tests; they do not establish full equivalence to the native programs. Add the following test families:

| Test family | Test design | Acceptance criterion |
|---|---|---|
| Frame invariants | Ideal and perturbed canonical bases | Orthogonality, determinant, handedness and fit residual within declared tolerances for orthonormal engines |
| Rigid-body invariance | Apply arbitrary global rotation and translation to a structure | Internal parameters unchanged within numerical tolerance |
| Strand reversal | Reverse strand listing and chain order | Expected sign/axis changes only; invariant quantities remain invariant |
| Helix direction | Parallel, antiparallel and reverse-listed helices | Explicitly defined orientation handling, no silent flips |
| Degenerate geometries | Collinear atoms, parallel/antiparallel axes, zero displacement | Invalid status with reason; no fabricated numeric value |
| Native 3DNA comparison | Curated structures and native executable output | Per-parameter error distribution and mapping documented |
| Native Curves+ comparison | Curves+ standard library and matching options | Separate comparison for frame, axis, groove and backbone outputs |
| Native NUPARM comparison | Reference inputs and executable output | NUPARM-specific values reproduced without orthogonalising its frame |
| Groove benchmark | Complete phosphate backbones | Atom-index mapping and width/depth residuals reported |
| Ensemble recovery | Synthetic ensemble with known covariance | RMSF and covariance recovered within sampling uncertainty |

## 10. Implementation order

### Stage A — definition and provenance layer

- Introduce a versioned `ParameterDefinition` schema.
- Store exact equations and frame conventions as structured metadata.
- Separate engine-native values from harmonised comparison values.
- Export frame metadata and per-value validity flags.
- Remove the duplicate groove-depth registry entry and clarify the NUPARM `dz` mapping.

### Stage B — geometry kernel

- Introduce explicit `Frame3D` types with orthonormality/handedness checks.
- Keep a separate `NUPARMFrame` type that permits its native non-orthogonal representation.
- Make all vector, angle, rotation and dihedral functions return robust validity information.
- Add frame transformation and invariance tests.

### Stage C — scientific validation

- Generate native-program reference outputs for curated structures.
- Compare exact residue/step mapping and parameter values.
- Define engine-specific tolerances from observed numerical differences rather than choosing arbitrary tolerances.
- Mark each parameter as `implemented_unvalidated`, `validated_native`, `validated_independent` or `provisional_model`.

### Stage D — molecular graphics viewer

The viewer must use a molecular structure representation, not only a nucleotide-centreline Plotly trace. Preserve atom and residue identity and provide:
- atomic, ball-and-stick, sticks, backbone, cartoon and surface representations;
- chain, residue, nucleotide, base-pair, atom and selection-expression selection;
- distance, angle, dihedral and plane measurements;
- base-pair and base-step frame glyphs;
- helical axis and groove overlays;
- sequence and parameter-linked highlighting;
- DNA–protein interface and contact-map selections;
- export of selected atoms, images and measurement tables.

A browser molecular viewer such as Mol* or 3Dmol.js should be evaluated for integration. The Python analytical engine remains responsible for scientific measurements; the viewer should not silently recompute parameters using a different convention.

## 11. Immediate decisions

1. Do not change numerical algorithms until their native output mapping and edge cases are tested.
2. Do not pool similarly named parameters across engines by label alone.
3. Preserve NUPARM's non-orthogonal frame as a distinct mathematical object.
4. Reclassify the current stiffness output as provisional.
5. Treat the current 3D Plotly display as an analytical trace viewer, not an atomic molecular graphics viewer.
6. Build the mathematical-definition/provenance layer before adding more parameter families.


## 12. Phase 2 implementation: validated frame kernel

The `nustruct_core.frames` module now provides a shared mathematical kernel. It does not replace the three engine-specific frame construction algorithms.

### 12.1 Coordinate convention

For an orthonormal frame, the three local axes are stored as the **columns** of \(R\), in laboratory coordinates. A local coordinate \(x_f\) maps to laboratory coordinates by

\[
 x_{lab}=R x_f+o, \qquad x_f=R^T(x_{lab}-o).
\]

The homogeneous transform is

\[
T_{lab\\leftarrow f}=\begin{bmatrix}R&o\\0&1\end{bmatrix}.
\]

`Frame3D` accepts only a proper rotation matrix satisfying \(R^TR=I\) and \(\det(R)=+1\) within the declared tolerance. It does not silently repair an invalid frame.

### 12.2 Relative transformations

For frames \(i\) and \(j\), the transformation from coordinates in frame \(j\) to coordinates in frame \(i\) is

\[
R_{i\\leftarrow j}=R_i^TR_j,\qquad
 t_{i\\leftarrow j}=R_i^T(o_j-o_i).
\]

The corresponding homogeneous transform is \(T_{i\\leftarrow j}\). The implementation labels this direction explicitly in exported tables. Its inverse is

\[
T_{j\\leftarrow i}=T_{i\\leftarrow j}^{-1}
=\begin{bmatrix}R^T&-R^Tt\\0&1\end{bmatrix}.
\]

### 12.3 Rotation-vector operations

The SO(3) exponential map is implemented with Rodrigues' formula. For rotation vector \(\omega=\theta u\),

\[
R=\exp([\omega]_\\times)=I+\frac{\sin\theta}{\theta}[\omega]_\\times+
\frac{1-\cos\theta}{\theta^2}[\omega]_\\times^2.
\]

The logarithm returns the principal axis-angle vector, with angle in \([0,\pi]\). Near zero and near 180 degrees, dedicated numerical branches are used. Degrees are accepted only through an explicit argument; radians are the default.

### 12.4 NUPARM frame preservation

`NUPARMFrame` stores the native \(X,Y,Z\) vectors and origin exactly as supplied. Its Gram matrix \(G=B^TB\), determinant and Frobenius orthogonality error are reported. A non-orthogonal frame cannot be converted to `Frame3D`; this avoids changing NUPARM's native construction through an undocumented Gram-Schmidt or polar-decomposition step.

### 12.5 Degeneracy and validity

The kernel reports invalid matrices, non-orthogonal or left-handed frames and near-zero vectors. An invalid frame is not silently converted to identity, and an undefined vector is not silently replaced by a zero vector. Engine-specific geometry routines still require further migration to propagate these status objects at each individual parameter calculation; this phase establishes the reusable primitives and frame-level diagnostics.

### 12.6 Exports

Each duplex analysis now writes:

- `reference_frames.csv`: engine, level, origin, axes, raw basis matrix, SO(3) validity, orthogonality error and determinant.
- `frame_transforms.csv`: adjacent-level homogeneous transforms for frames that pass SO(3) validation, plus the relative rotation vector (radians) and translation (Å).

NUPARM frames that fail SO(3) validation remain in `reference_frames.csv` and are deliberately excluded from rigid-body transformation exports. This is an explicit method limitation, not missing data.

### 12.7 Validation performed

The added tests cover exponential/logarithm round trips, the 180-degree branch, local/laboratory coordinate round trips, global rigid-motion invariance of relative transforms, inverse transforms under reversed step order, preservation of non-orthogonal NUPARM axes, and degenerate-frame/vector reporting. These tests validate the mathematical kernel; they do not yet establish full native-program equivalence or biological strand-reversal invariance of every reported DNA parameter.
