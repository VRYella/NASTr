# Phase 9 — Residue-to-base-pair correspondence (0.12.0-alpha)

## Purpose

Phase 9 establishes an explicit mapping from a selected molecular residue to a detected duplex base-pair level and the associated engine-native parameter rows. The mapping is identity-based and preserves the distinction between residue identity, base-pair level and base-pair-step level.

## Identity model

A residue is keyed by `(chain, author residue number, insertion code, residue name)`. This avoids assuming that coordinate-array order or residue numbering is continuous. Each detected `helix.pairs` entry defines one base-pair level, with strand-I and strand-II residue identities stored as separate rows. The level follows the detected helix pair order.

The molecular viewer's displayed residue label is used only as a UI lookup key. The correspondence table retains the complete identity fields, so labels are not the sole scientific identifier.

## Parameter linkage

- Base-pair tables (`bp`) are selected by their 1-based `bp` index.
- Step and helical tables (`step`) are selected by adjacent 1-based step indices `k-1` and `k` around selected base-pair level `k`, subject to helix bounds.
- 3DNA groove values retain their native step index.
- Curves+ groove values retain their half-integer level coordinates (`k-0.5`, `k+0.5`).
- Curves+ axis values retain their integer level coordinate.
- NUPARM values are shown only where the NUPARM engine produced a corresponding table; parallel duplexes remain unsupported by that engine.

No cross-engine parameter definitions are merged or relabelled by this layer.

## Unpaired and unresolved residues

A selected nucleotide that is not part of a detected helix pair is reported as unpaired/unassigned. NASTr does not infer a base-pair partner merely to populate a parameter panel. Residues absent from a particular engine's output remain absent rather than being filled with values from another engine.

## Validation and limitations

Synthetic tests cover chain identity, insertion codes, strand membership, level selection and engine-native row extraction. A 1BNA end-to-end smoke check was also performed against the current analysis adapter. The mapping inherits the base-pair assignments and ordering produced by NASTr's detector; it is not an independent experimental determination of pairing. Complex cases (modified bases, ambiguous pairing, multi-model structures, missing backbone links, noncanonical and higher-order nucleic-acid structures) require additional dedicated validation.
