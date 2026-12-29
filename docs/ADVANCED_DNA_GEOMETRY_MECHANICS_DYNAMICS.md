# NASTr advanced DNA geometry, curvature, mechanics and dynamics

## Scope and reporting philosophy

This document specifies the implemented groove, curvature and ensemble-analysis components. The software distinguishes measurements made from an experimental coordinate model from sequence-model predictions and ensemble-derived estimates. A single coordinate model is a static structural observation; it does not provide a time series, an equilibrium covariance matrix or a direct measurement of mechanical stiffness.

Every result must retain its source method, units, coordinate convention, data requirements and limitations. Missing or unsupported values are reported as unavailable rather than replaced with guessed values.

## 1. Groove geometry

### 1.1 Curves+-style groove width and depth

The NASTr Curves+-style implementation follows the spline-based backbone approach described in `nustruct_core/curves.py` and the Curves+ method literature. Phosphate-backbone coordinates are interpolated with cubic Hermite splines. For points on the two opposing backbone splines, a distance matrix is formed:

\[
D_{ij}=\|\mathbf p_1(s_i)-\mathbf p_2(s_j)\|_2.
\]

Local minima are searched along the relevant anti-diagonals. The geometric width is corrected for the assumed backbone radii:

\[
W=D_{\min}-2w_{\mathrm{back}},\qquad w_{\mathrm{back}}=2.9\;\text{Å}.
\]

The depth is measured from the width-vector midpoint to the local base-pair reference midpoint and corrected by the base contribution:

\[
D_{\mathrm{groove}}=\|\mathbf m_{\mathrm{width}}-\mathbf m_{\mathrm{base}}\|_2-w_{\mathrm{base}},
\qquad w_{\mathrm{base}}=3.5\;\text{Å}.
\]

The two groove classes (`W12`, `W21`) are assigned using the sign of the width-vector midpoint projected onto a local pseudo-dyad reference. In duplexes these are reported as the two groove profiles; their major/minor labels follow the implementation's local reference convention. Groove widths and depths are not equivalent to a single phosphate–phosphate distance.

### 1.2 3DNA-style phosphate-reference groove measurements

The 3DNA-style implementation reports raw phosphate–phosphate distances and refined estimates. The raw widths are corrected by subtracting 5.8 Å, corresponding to two phosphate van der Waals radii in this implementation:

\[
W_{\mathrm{P-P,corrected}}=W_{\mathrm{P-P,raw}}-5.8\;\text{Å}.
\]

The refined widths use local phosphate-vector orientations. NASTr preserves `minor_PP`, `minor_refined`, `major_PP`, `major_refined` and their corrected forms as distinct columns. Terminal positions and missing phosphate atoms can make individual values unavailable.

### 1.3 Interpretation

Curves+-style spline widths/depths and 3DNA-style phosphate-reference widths are method-specific observables. NASTr does not average them or imply numerical equivalence. Comparisons must retain the method label and use matched residue/step positions.

## 2. Observed structural curvature

For an ordered sequence of base-pair midpoint coordinates \(\mathbf r_i\), define consecutive chord vectors:

\[
\mathbf a_i=\mathbf r_i-\mathbf r_{i-1},\qquad
\mathbf b_i=\mathbf r_{i+1}-\mathbf r_i.
\]

The turning angle is

\[
\phi_i=\cos^{-1}\left(\frac{\mathbf a_i\cdot\mathbf b_i}
{\|\mathbf a_i\|\|\mathbf b_i\|}\right).
\]

A discrete local curvature estimate is

\[
\kappa_i=\frac{2\sin(\phi_i/2)}{(\|\mathbf a_i\|+\|\mathbf b_i\|)/2}
\quad [\text{Å}^{-1}],
\]

and the corresponding local radius is \(R_i=1/\kappa_i\) when \(\kappa_i>0\). The measure is derived from the supplied structural coordinates and is therefore called **observed structural curvature**. It is not a sequence-only intrinsic-curvature prediction.

## 3. Sequence-dependent intrinsic curvature: BMHT wedge model

NASTr includes a sequence-only wedge-model trajectory using the Bolshoy–McNamara–Harrington–Trifonov (BMHT) empirical dinucleotide model. The model assigns dinucleotide-dependent roll, tilt and twist values. The 10 unique step representatives cover the 16 directed dinucleotides by reverse-complement equivalence. For the complementary orientation, roll and twist are retained and tilt changes sign, consistent with the convention described for the model family. The table below lists the BMHT values transcribed from the Bolshoy model as reproduced in Goodsell and Dickerson (1994), Table 1c.

| Representative step | Roll (°) | Tilt (°) | Twist (°) |
|---|---:|---:|---:|
| AA | -6.5 | 3.2 | 35.62 |
| GA | 8.4 | -0.3 | 27.70 |
| GG | 1.2 | -1.8 | 33.67 |
| AT | 6.7 | 0.0 | 29.80 |
| GC | -2.1 | -4.6 | 36.90 |
| TA | 2.6 | 0.0 | 31.50 |
| CA | -0.9 | -0.7 | 34.40 |
| AG | -5.0 | 0.0 | 40.00 |
| AC | 0.9 | 0.0 | 36.00 |
| CG | 1.6 | 3.1 | 34.50 |

For a dinucleotide step, the wedge magnitude is

\[
\omega_i=\sqrt{\mathrm{roll}_i^2+\mathrm{tilt}_i^2}.
\]

The predicted base-pair frame is propagated using the explicitly adopted rotation composition

\[
\mathbf R_{i+1}=\mathbf R_i\,\mathbf R_z(\mathrm{twist}_i)
\,\mathbf R_x(\mathrm{roll}_i)\,\mathbf R_y(\mathrm{tilt}_i).
\]

The idealized centreline is propagated by

\[
\mathbf r_{i+1}=\mathbf r_i+h\,\mathbf R_{i+1}\mathbf e_z,
\]

where \(h=3.4\) Å is the default rise and \(\mathbf e_z=(0,0,1)^T\). The output includes the dinucleotide roll/tilt/twist profile and the resulting idealized three-dimensional trajectory. A local path-curvature profile is calculated from the generated centreline using the discrete curvature expression above.

**Model limitations:** this is an empirical ground-state tendency model, not an atomistic structure, molecular-dynamics simulation or sequence-specific free-energy minimum. The Euler composition and coordinate conventions are stated explicitly so that they can be compared and revised during validation. Predictions should be compared against independent curved-DNA constructs, solution curvature measurements or validated sequence-dependent models before biological interpretation. The BMHT model was fitted to gel mobility/circularization observations and has known model-specific limitations; no single dinucleotide parameter set is universally predictive.

## 4. Dynamic flexibility from coordinate ensembles

Dynamic flexibility is available only when the input contains multiple coordinate models, for example an NMR ensemble or a multi-model PDB ensemble. The current implementation aligns each model to a reference model using Kabsch superposition of common nucleotide C1′ atoms.

For model \(m\), after rigid-body alignment, the coordinate of nucleotide anchor \(i\) is \(\mathbf r_{im}\). Its ensemble mean is

\[
\bar{\mathbf r}_i=\frac{1}{M}\sum_{m=1}^{M}\mathbf r_{im}.
\]

The positional root-mean-square fluctuation is

\[
\mathrm{RMSF}_i=\sqrt{\frac{1}{M}\sum_{m=1}^{M}
\|\mathbf r_{im}-\bar{\mathbf r}_i\|^2}.
\]

NASTr also reports base-normal angular fluctuations. These quantities describe variation across the supplied models. They are not automatically equivalent to equilibrium MD fluctuations: NMR conformers may be restraint-derived, and model populations need not represent Boltzmann weights. The current implementation does not yet parse DCD/XTC trajectories or correct for temporal autocorrelation. The six-dimensional stiffness covariance is currently estimated from the first detected duplex in each model; nucleotide RMSF includes all common recognized nucleotide C1′ anchors.

At least three coordinate models and three common nucleotide anchors are required by the current implementation. More models are strongly recommended for stable estimates.

## 5. Effective mechanical stiffness from ensemble covariance

For a six-dimensional base-pair-step deformation vector

\[
\mathbf q=(\mathrm{Shift},\mathrm{Slide},\mathrm{Rise},
\mathrm{Tilt},\mathrm{Roll},\mathrm{Twist})^T,
\]

NASTr estimates within-step fluctuations across coordinate models, subtracts the mean for each matched step, and pools residuals to estimate covariance \(\mathbf C\). A small diagonal ridge term is added for numerical regularization:

\[
\mathbf C_\lambda=\mathbf C+\lambda\mathbf I.
\]

Under a harmonic approximation and an equilibrated Gaussian ensemble,

\[
\mathbf K\approx k_B T\,\mathbf C_\lambda^{-1}.
\]

The current report includes the full covariance matrix, the full effective stiffness matrix and its diagonal elements. Because translational coordinates are in Å and rotational coordinates are in degrees, the matrix has mixed coordinate units. It must not be interpreted as a conventional homogeneous force-constant matrix without unit transformation and a fully specified statistical-mechanical model.

The estimate is **not** a force-field-derived material constant. Its interpretation requires adequate sampling, a suitable equilibrium ensemble, matched structural states, consideration of temporal correlations and careful treatment of sequence-dependent step means. Pooled steps are not independent replicates. The software reports these qualifications alongside the estimate.

A single crystal structure cannot determine mechanical stiffness. When no suitable ensemble is present, NASTr reports the component as unavailable.

## 6. Visualization and output

The advanced analysis view provides:

- Interactive 3D nucleotide backbone, base-centre and base-normal display.
- Optional residue-level RMSF colouring when an ensemble result is available.
- Source-separated major/minor groove profiles with missing values retained.
- Observed curvature and local step-bend profiles.
- Sequence-dependent roll, tilt and wedge profiles.
- Interactive predicted three-dimensional sequence-directed centreline.
- Ensemble RMSF and base-normal fluctuation profiles.
- Deformation covariance heatmap and effective stiffness table.
- Downloadable CSV tables for each advanced analysis.

All figures retain physical units, sequence/position context and hover details. Plot dimensions and traces are designed for interactive inspection and export, but final publication figures should still be reviewed for journal-specific resolution and accessibility requirements.

## 7. Validation requirements before strong claims

1. Verify the BMHT table transcription and complementary-step sign handling against the original model publication and independent implementations.
2. Test predicted curvature on held-out synthetic curved-DNA constructs and published solution measurements; do not validate on the training set alone.
3. Compare observed structural curvature against independently generated helical axes and known coordinate transformations.
4. Benchmark groove widths/depths against native Curves+ and 3DNA outputs on structures with complete phosphate backbones.
5. Test ensemble RMSF after controlled rigid-body perturbations and known synthetic coordinate fluctuations.
6. Test covariance/stiffness recovery on synthetic Gaussian ensembles with known covariance, then on independent equilibrated MD ensembles.
7. Report sample count, missing-data fraction, covariance condition number, regularization strength and sensitivity to model/trajectory selection.

## References

- Bolshoy A, McNamara P, Harrington RE, Trifonov EN. Curved DNA without A-A: experimental estimation of all 16 DNA wedge angles. *Proc Natl Acad Sci USA*. 1991;88:2312–2316. DOI: [10.1073/pnas.88.6.2312](https://doi.org/10.1073/pnas.88.6.2312).
- Goodsell DS, Dickerson RE. Bending and curvature calculations in B-DNA. *Nucleic Acids Res*. 1994;22:5497–5503. DOI: [10.1093/nar/22.24.5497](https://doi.org/10.1093/nar/22.24.5497).
- Crothers DM. DNA curvature and deformation in protein–DNA complexes: A step in the right direction. *Proc Natl Acad Sci USA*. 1998;95:15163–15165. DOI: [10.1073/pnas.95.26.15163](https://doi.org/10.1073/pnas.95.26.15163).
- Lavery R, Moakher M, Maddocks JH, Petkeviciute D, Zakrzewska K. Conformational analysis of nucleic acids revisited: Curves+. *Nucleic Acids Res*. 2009;37:5917–5929. DOI: [10.1093/nar/gkp608](https://doi.org/10.1093/nar/gkp608).
- Lankas F et al. DNA basepair step deformability inferred from molecular dynamics simulations. See the cited DNA mechanics literature for the model-specific covariance assumptions; do not treat parameter sets as interchangeable.
