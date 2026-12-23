# Computational core provenance

The `nustruct_core/` package is an integrated copy of the user's uploaded DNAgeom Python package. Its algorithms, data structures and limitations are retained unless explicitly changed in the NASTr adapter. The Streamlit UI, parameter registry, compatibility exporter, sequence-aware comparison and whole-structure interaction engine are NASTr integration/development components.

The source DNAgeom `structure.py` documents that standard base geometries and the residue-name list derive from 3DNA v2.4 configuration data and cites Lu & Olson (2003, 2008). Preserve those attributions and check the upstream distribution terms before redistribution or public release. The uploaded DNAgeom archive did not include a separate license file; therefore this package does not assert a new license for the inherited computational core.

No native 3DNA, Curves+ or NUPARM executable is bundled. Optional native validation is available only when the user configures the corresponding local executables/libraries. NASTr's default compatibility exports retain engine-specific tables and columns but are not byte-identical native output files. Numerical compatibility remains to be benchmarked against native executables.

## New NASTr modules

- `parameter_registry.py`: central parameter metadata and engine-specific table/column mappings.
- `compatibility.py`: CSV/TSV/JSON/Excel legacy-oriented exports and provenance manifest; optionally includes parsed native reference tables.
- `advanced_analysis.py`: global sequence alignment, residue-mapped parameter comparison, angular difference wrapping, pair-origin Kabsch RMSD, and candidate interaction graph construction.
- `tests/test_registry_compatibility_advanced.py`: tests for registry coverage, compatibility export, sequence-aware self-comparison and interaction graph structure.


## Whole-structure interaction module

`whole_structure_interactions.py` is a new NASTr module. It uses the existing coordinate reader and nucleotide recognition routines, but searches all recognized nucleotide residues rather than relying on the helix detector. Candidate contacts are generated using spatial hashing and canonical-base donor/acceptor templates. Explicit hydrogen angles are evaluated only for hydrogens present in the coordinate file. The edge and cis/trans labels are provisional. DSSR is an optional external reference executable and is not bundled. The module's current regression test establishes execution and output schema on a bundled nucleosome structure; it does not establish scientific sensitivity/specificity.
