# Phase 7 — DNA-specific molecular representations

## Scope

This phase adds DNA-aware structural overlays to the atomistic molecular viewer. It does not replace the existing coordinate parser, connectivity engine, 3DNA/Curves+/NUPARM geometry engines, or the separate whole-structure interaction analysis.

## 1. Canonical nucleotide recognition

The visualization layer recognizes standard residue aliases for A, G, C, T and U. Unknown modified residues are not assigned canonical base-ring geometry by name similarity. The canonical ring atom sequences used for display are:

- Purines (A/G): N9–C8–N7–C5–C6–N1–C2–N3–C4.
- Pyrimidines (C/T/U): N1–C2–N3–C4–C5–C6.

The ring atom coordinates are taken directly from the input structure.

## 2. Least-squares base-plane fitting

For the available ring atom coordinates \(\mathbf{x}_k\), the centroid is

\[
\bar{\mathbf{x}}=\frac{1}{N}\sum_{k=1}^{N}\mathbf{x}_k.
\]

The centered coordinate matrix is \(A_k=\mathbf{x}_k-\bar{\mathbf{x}}\). Singular-value decomposition

\[
A=U\Sigma V^T
\]

provides the fitted plane normal as the right singular vector associated with the smallest singular value:

\[
\mathbf{n}=V_{:,3},\qquad \|\mathbf{n}\|=1.
\]

The orthogonal residual for atom \(k\) is \(d_k=A_k\cdot\mathbf{n}\), and the reported plane RMS is

\[
\mathrm{RMS}_{plane}=\sqrt{\frac{1}{N}\sum_k d_k^2}.
\]

A plane is considered geometrically displayable when at least three ring atoms are available, the in-plane coordinates are not degenerate, and the RMS is finite and no greater than the configurable code-level threshold (default 0.35 Å). This is a visualization quality criterion, not a chemical validation threshold. The normal sign is made deterministic for display; it must not be interpreted as a strand-polarity or chirality assignment.

The plane patch is a triangulated visual overlay through the observed ring atoms. It is not a solvent-accessible surface, molecular surface, or a physical electron-density surface.

## 3. Donor–acceptor distance candidates

The viewer implements a conservative canonical heavy-atom role table for A/G/C/T/U. For donor coordinate \(\mathbf{r}_D\) and acceptor coordinate \(\mathbf{r}_A\), it reports a candidate when

\[
0.1\ \text{Å}<d_{DA}=\|\mathbf{r}_D-\mathbf{r}_A\|\le d_{max},
\]

where the UI default is \(d_{max}=3.6\) Å. Same-residue donor/acceptor pairs are excluded.

These are **donor–acceptor distance candidates**, not validated hydrogen bonds. The current DNA-specific overlay does not establish protonation or tautomer state, donor hydrogen assignment, donor–hydrogen–acceptor angular geometry, water mediation, or energetic favourability. It must not be used to claim a hydrogen bond solely from the displayed distance. The separate whole-structure interaction analysis has additional explicit-hydrogen angle handling and should remain the more detailed analysis path.

## 4. Molecular overlays

The Plotly viewer can independently show:

- element-coded atom markers;
- chemically sourced/template-based covalent connectivity;
- canonical base-ring connectivity through the existing chemical-template path;
- fitted base-plane patches and normal vectors;
- P and C1′ backbone traces;
- dashed donor–acceptor distance candidates.

The selected nucleotide option filters base-plane overlays and highlights matching atom markers. Other molecular traces remain visible to preserve structural context.

## 5. 1BNA smoke test

The included 1BNA example contains 486 displayed heavy atoms, 24 recognized canonical nucleotide base planes, and 24 valid plane fits under the default RMS criterion. The distance-only donor–acceptor search returns candidate contacts; their count is dependent on the cutoff and is not a count of validated hydrogen bonds.

## 6. Limitations and next validation steps

1. Add explicit-H angle qualification to the viewer overlay by reusing the chemically aware interaction analysis, while preserving the distinction between candidates and validated geometry.
2. Add explicit atom/residue picking events and synchronize them with frame and parameter tables.
3. Add proper ribbon/cartoon representations for proteins and nucleic-acid backbone.
4. Add bond-order-aware rendering from mmCIF chemical-component metadata.
5. Validate plane fitting and donor/acceptor candidate outputs against independent structural datasets and curated interaction annotations.
6. Add molecular surface calculations only after selecting and documenting the surface definition (van der Waals, solvent-accessible, or solvent-excluded) and probe radius.

## Scientific interpretation

All coordinates and distances are in Å. Base planes describe the observed deposited coordinates. Donor–acceptor contacts are geometric screening candidates only. Neither feature changes the existing base-pair or base-step parameter calculations.
