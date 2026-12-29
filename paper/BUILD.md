# Build

The manuscript reads the tables in the root folder of this repository. They are
unchanged since commit `197a7a383fd72ecc2c78b53194d22e563b3d2913`, which the paper
cites. The source uses etch-and-sketch v2.5.2, my own LaTeX style, which is not public.

## Prerequisites

- Python 3 with NumPy, pandas, PyArrow, and Matplotlib
- etch-and-sketch v2.5.2 with its TeX and Python support files
- a LuaLaTeX installation supported by the etch-and-sketch build script

## Reproduce numbers, checks, figures, and paper

From this folder:

```sh
python3 reconcile.py --repo .. --out constants.json

python3 verify_review.py --repo ..

python3 make_figures.py \
  --repo .. \
  --out figures \
  --kit-python /path/to/etch-and-sketch/python

/path/to/etch-and-sketch/build.sh communication-transport.tex
```

`make_figures.py` reads the pinned Parquet tables directly. It treats exact
zeros as zeros: categorical panels are used where a logarithmic axis would
otherwise require inventing a positive display floor, and symmetric-log axes
are used only where zero and signed values must share one quantitative panel.

In 243 of the 564 rows of `thomas_wigner.parquet` the model operator on the
dominant plane has negative determinant and hence no compact angle.
`has_compact_angle` in `reconcile.py` finds these rows. `reconcile.py` leaves
them out of the medians of `|phi_model|` and of the occupancy (Table 11), and
`make_figures.py`, which imports this function, leaves them out of Figure 6.

## Verification

The supplied reference PDF was built twice in a clean working directory and
checked as follows:

- 34 pages on US letter paper;
- no undefined references;
- no overfull or underfull boxes;
- no Type 3 fonts;
- no page-break or math-font faults under the etch-and-sketch page checker;
- the headline constants agree with `constants.json`, which `reconcile.py`
  regenerates from the pinned Parquet tables. Not every number in the manuscript
  is in that file: the rest are read from the same tables, from
  `model_summary.json`, from the run report (run time, peak memory, test count),
  from `rw_pca_projectors.npz` (Sections 8.1 and 8.2), or from
  `gauge-rotary-2026-12-22/` (Sections 6.3 and 8.2).

These checks describe the reference PDF supplied with the original build. The current PDF was built
with LuaLaTeX on 28 December 2026 and has 43 pages, no undefined references
and no overfull boxes. `fig_dissociation.pdf` also
reads `fibre_arm.csv` in `gauge-rotary-2026-12-22/raw/pythia-70m/` and
`raw/pythia-160m/`. Both files are in the repository, and `make_figures.py`
expects the folder next to it. The 16 arrays (`*.npz`) of the same run are
attached to release `v1.0.0` of this repository as `gauge-rotary-arrays.zip`, because of
their size. No figure needs them: `analyse.py` and `composite_state.py` in that folder
read them. To use them, unpack the archive in `gauge-rotary-2026-12-22/`; its paths begin with `raw/`.

The container used for the supplied reference PDF lacked LuaLaTeX's
`luaotfload` runtime, so the final validation build used XeLaTeX with the same
bundled Libertinus and Kalam font files and the same etch-and-sketch styles.
The source remains compatible with the package's standard LuaLaTeX build when
that runtime is present.

## Verification boundary

The checks establish agreement between the manuscript and the published
Parquet tables. They do not regenerate those tables from model weights.
The gauge and fixed-Gram results of December 2026 are separate: they are not in
the tables of the pinned commit, and `gauge-rotary-2026-12-22/` holds their plan,
scripts, logs, tables and summaries. Their arrays are attached to the release named above. The NPZ
paths in the pinned repository were Git LFS pointer stubs in the validation
environment; neither the figures nor `constants.json` depend on them. The paper
says which numbers of Sections 8.1 and 8.2 were read later from a full copy of
`rw_pca_projectors.npz`.
