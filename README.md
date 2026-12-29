# NASTr ChimeraX Studio (`v1.0.1-studio`)

Nucleic Acid Structural, Epistemic & Mechanical Studio — built on **NASTr** by Venkata Rajesh Yella, integrating **3DNA**, **Curves+**, and **NUPARM** analysis engines with ChimeraX-standard interactive 3D rendering, epistemic coordinate-uncertainty reporting, elastic frustration mechanics, non-B motif detection, multi-tool CDI auditing, and crystal origin reorientation.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

For optional local accelerators (`pyarrow`, `pytest`, `numba`, `gemmi`, `rdkit`):

```bash
pip install -r requirements-full.txt
pytest tests/test_studio_upgrades.py tests/test_frames.py tests/test_smoke.py
python scripts/benchmark_suite.py
```

## Key Upgrades in `v1.0.1-studio`

- **Circular Parameter Atlas** (`examples/nastr_parameter_circle.png` & `.svg`, plus interactive Plotly Sunburst) replacing `nbdcircle.JPG` on the Studio Home page.
- **ChimeraX-Standard 3D Viewer** (`nustruct_core/chimerax_viewer.py`): pinned **3Dmol.js 2.5.5** with 4 studio presets, depth fog, crisp silhouettes, oriented Tsukuba base-pair slabs, strain-colored Curves+ axis tubes, quartet discs, kink rings, 2× PNG snapshot, lazy-loaded **Mol\* 5.12.0**, and portable **MolViewSpec (`.mvsj`)** export.
- **Epistemic & Mechanical Core** (`nustruct_core/epistemic_mechanics.py`): B-factor inverse-variance weighted Kabsch fits, Lie-algebra `SO(3)` step audit & Tikhonov screw-axis conditioning, backbone `BI/BII` & Fourier pucker labels, mode-split elastic strain ΔU (`kBT`) with non-harmonic guard, tetranucleotide (`X[YZ]W`) rise / σ / k_rise, `cgNA+` 42×42 block assembly, Huber kink detector, G/I-quadruplex quartet detector (verified: 10 quartets in `fiber_polyI_quadruplex.pdb`, 3 in `1KF1.cif`), `C:C+` i-motif screening, Klenin & Langowski (2000) Gauss writhe (`Wr`, `Tw`, `Lk`), triple-mode origin reorientation (`global_helix`, `central_bp`, `none`), and **Convention Disagreement Index (CDI)**.
- **Authoritative Reference Templates** (`nustruct_core/data/templates/`): 9 Olson (2001) templates (`A, C, G, T, U, I, 5MC, 5CM, 3MA`), 796 modified-base aliases (merging X3DNA `baselist.dat`, NUPARM `*Variants.name`, and curated epigenetic/damaged overrides), and Curves+ `standard_b.lib`.
- **Original-Tool Parsers** (`compatibility.py`): X3DNA `bp_step.pars`, NUPARM `.PRM`, Curves+ `.lis`, and `pyCurves` JSON.
- **Streamlit Cloud Ready**: lean `requirements.txt` with zero mandatory JAX or VTK dependencies.

## References

- Lu XJ, Olson WK. 3DNA. *Nucleic Acids Research* (2003), `10.1093/nar/gkg680`; *Nature Protocols* (2008), `10.1038/nprot.2008.104`.
- Lavery R et al. Curves+. *Nucleic Acids Research* (2009), `10.1093/nar/gkp608`.
- Bansal M, Bhattacharyya D, Ravi B. NUPARM and NUCGEN. *CABIOS* (1995), `10.1093/bioinformatics/11.3.281`.
- Klenin K, Langowski J. Computation of writhe in modeling of supercoiled DNA. *Biopolymers* (2000).

## What Changed in `v1.0.1-studio`

- `nustruct_core/curves.py`: `find_curves_library()` now auto-detects the bundled official `nustruct_core/data/templates/standard_b.lib` (environment variables `CURVES_STANDARD_LIB`, `CURVES_LIB`, and `CURVES_HOME` still take precedence), removing the up to 1.52° Twist/H-Twist and 0.08 Å Slide delta versus the BSD fallback.
- `compatibility.py` & `ui.py`: added `parse_x3dna_out()` and delegated `.out`, `.PRM`, and `.lis` file-upload parsing to the authoritative `nustruct_core/native.py` parsers; active Curves+ library source is displayed in the analysis header.
