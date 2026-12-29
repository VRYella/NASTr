# Phase 8 — Interactive molecular selection (0.11.0-alpha)

## Objective

Make the DNA-aware molecular representation the primary inspection surface in the advanced workspace and establish a stable selection path from a clicked atom to its nucleotide-level structural annotations.

## Selection identity

Each atom marker carries a six-field custom payload:

1. displayed residue identity (`chain:resname+residue number+insertion code`),
2. atom name,
3. residue index from the parsed coordinate structure,
4. chain identifier,
5. residue number,
6. residue name.

The payload is independent of the plotted point's transient index within an element-specific trace. This is important because atoms are grouped into separate element traces for rendering.

## Current selection response

When the Streamlit Plotly selection API is available, selecting an atom resolves the parent nucleotide and presents:

- atom names, elements and Cartesian coordinates (Å),
- fitted nucleobase-plane RMS and validity status, when a canonical base plane is available,
- the fitted plane normal, explicitly identified as a display convention rather than a chirality or strand-polarity assignment,
- donor–acceptor distance candidates involving the selected nucleotide, retaining the existing qualification that these are not validated hydrogen bonds.

The manual residue selector remains available as a fallback and for direct navigation.

## Mathematical and scientific boundaries

The selection layer does not recalculate structural parameters. It exposes existing coordinate-derived annotations and keeps engine-derived values separate. In particular, a residue index is not assumed to equal a 3DNA, Curves+ or NUPARM base-pair frame level. The engines use distinct frame constructions and may differ in residue inclusion, strand ordering and indexing. Therefore, the current release does not claim that clicking any atom automatically resolves every engine parameter.

A complete atom-to-parameter mapping requires an explicit correspondence table for each engine, including chain/strand identity, residue-to-base-pair membership, pairing status, frame level and step adjacency. This must be validated on duplexes with missing residues, mismatches, noncanonical pairs, multiple chains and non-contiguous numbering before being used for scientific interpretation.

## Validation

Regression tests verify that atom traces contain the stable custom payload, that selection payloads parse correctly, that selected nucleotide reports contain atom-level coordinates and base-plane annotations, and that empty/malformed selection events fail safely. The full test suite passes 53 tests.

## Runtime limitation

Interactive click selection depends on a Streamlit release whose `st.plotly_chart` supports `on_select` and `selection_mode`. The UI catches the unsupported-argument case and retains the manual residue selector. A live browser interaction test has not been performed in this build environment.
