# NASTr Phase 3 — Reference-frame reconstruction and visualization

## Scope

This phase exposes the engine-produced base-pair reference frames and adjacent-frame transformations for inspection. It does **not** replace the native frame-construction algorithms of 3DNA, Curves+, or NUPARM. The viewer displays the exact frames returned by each existing engine adapter.

## Coordinate convention used by the common rigid-frame layer

For an orthonormal right-handed frame, the basis matrix has the local axes as columns:

\[
R=[\hat{x}\;\hat{y}\;\hat{z}],\qquad R^TR=I,\qquad \det R=+1.
\]

A point in local coordinates is mapped to laboratory coordinates by

\[
\mathbf{x}_{lab}=R\mathbf{x}_{local}+\mathbf{o}.
\]

The inverse mapping is

\[
\mathbf{x}_{local}=R^T(\mathbf{x}_{lab}-\mathbf{o}).
\]

The homogeneous frame matrix is

\[
T_{lab\leftarrow local}=\begin{bmatrix}R&\mathbf{o}\\0&1\end{bmatrix}.
\]

## Adjacent-frame transformation

For frame \(i\) and frame \(i+1\), the exported transformation is explicitly

\[
T_{i\leftarrow i+1}=T_{lab\leftarrow i}^{-1}T_{lab\leftarrow i+1}
=\begin{bmatrix}
R_i^TR_{i+1}&R_i^T(\mathbf{o}_{i+1}-\mathbf{o}_i)\\0&1
\end{bmatrix}.
\]

It maps coordinates expressed in frame \(i+1\) into frame \(i\):

\[
\mathbf{x}_i=R_{i\leftarrow i+1}\mathbf{x}_{i+1}+\mathbf{t}_{i\leftarrow i+1}.
\]

The rotation vector is the principal logarithm

\[
\boldsymbol{\omega}=\operatorname{Log}(R_{i\leftarrow i+1})^\vee,
\]

reported in radians. Its norm is the principal rotation angle in [0, π]. It is **not** the CEHS Tilt/Roll/Twist decomposition and must not be labelled as such.

## Engine-specific handling

- **3DNA:** the exported frames are the base-pair middle frames returned by the existing CEHS-based `base_pair_frames` calculation.
- **Curves+:** the exported frames are the base-pair frames returned by the Curves+ adapter. Their native construction is retained.
- **NUPARM:** native X, Y and Z vectors are exported verbatim. If the basis is not in SO(3), no SE(3) transformation is generated. The visualization draws the vectors as supplied and does not normalise, orthogonalise, or project them onto SO(3).

Consequently, the common viewer is a common **inspection interface**, not a claim that the engines use identical frame definitions.

## Viewer semantics

- Red: native x axis.
- Green: native y axis.
- Blue: native z axis.
- Grey: ordered base-pair frame origins.
- The selected base-pair frame is drawn with thicker axes.
- Axis display length is a visualization scale in Å; it does not alter stored vectors or calculations.
- Selected base-pair and following-step tables are shown from the same engine result object.

## Validation

The phase adds a viewer smoke test using synthetic exported frame tables. The integrated pipeline was also exercised on the bundled `examples/1bna.pdb`: 12 frames were exported for each of 3DNA, Curves+, and NUPARM; 11 adjacent transforms were exported for 3DNA and Curves+. NUPARM transformations were omitted where its native frame failed SO(3) validation. These are integration checks, not independent validation against native executable outputs.

## Limitations and next validation

1. The viewer currently displays base-pair frames, not fitted per-base ring-atom frames. The latter require retaining the two constituent base frames from each engine.
2. Frame-to-step correspondence is ordinal within each detected helix. A future sequence-aware residue map should be used for discontinuous or irregular helices.
3. The rotation-vector representation is useful for auditing a rigid transformation but is not a substitute for engine-specific helical or CEHS parameters.
4. Native executable comparisons and independent reference-structure validation remain necessary before claiming numerical equivalence.
5. This Plotly viewer is an analytical frame inspector, not yet a full atomistic molecular graphics viewer comparable to ChimeraX or PyMOL.
