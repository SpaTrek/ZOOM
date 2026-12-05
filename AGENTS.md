# Working with ZOOM

This is the current analysis repository, `SpaTrek/ZOOM`. The published tutorial
is built from the separate `ShuyangNie/ZOOM` repository.

## Running an analysis

Use [ZOOM Agent Skill](skills/zoom-analysis/SKILL.md) for spatial-phenotype
analyses, public reference-data acquisition, and tutorial reproduction. It
routes to input, data, workflow and output guidance. An analysis task normally
creates a separate working directory and does not require editing this package.

Install into a dedicated environment with `python -m pip install .`. Use
`python -m zoom run --help` to inspect the CLI. Scientific inputs are not bundled.
Optional null models use `.[spatial]` and `.[eigenstrapping]`; the latter has
NumPy/SciPy compatibility constraints. Record the installed Git commit.

## Scientific invariants

* Align regional rows and gene identifiers by labels; check the spatial domain,
  atlas, mask and null geometry before analysis.
* Preserve existing GSS in `adata.layers['gss']`. In a constructed `ZOOM_SC`, X
  contains GSS; retain the original RNA reference separately.
* Preserve the current PLS permutation statistic, which scores surrogate-fit
  predictions against the original observed phenotype, unless the user requests
  a separately documented methodological change.
* The tutorial is FG2 with 14 fixed components and negative-pole 35-gene scoring.
  The paper's archived 30-gene analysis and the README's ΔMT example are separate.
* `group_bh` is a weighted group procedure, not independent BH within each group.
  Its string flags require explicit comparison with `'True'`.
* Input files are retained; generated analyses use separate output directories.
  Respect the user's compute limits and available scheduler/affinity allocation.

## Editing and checking

Keep code and notebook comments concise and in academic English. Scientific
implementation is in `zoom/`, regression tests in `tests/`, and published-figure
workflows in `paper/`. Read `paper/PROVENANCE.md` and `paper/VALIDATION.md` before
claiming full paper reproduction. Computational analyses do not imply that
experimental figures should be executed or changed.

Run checks appropriate to the change. The package regression command is:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2 \
  python -m unittest discover -s tests -v
```

The agent downloader is standard-library-only and can be checked separately:

```bash
python -m unittest discover -s tests -p test_agent_data.py -v
```

Keep the skill self-contained when installed outside the checkout. Do not put
author-specific server paths, credentials, research datasets or generated
analysis outputs into the skill. Update its references when public interfaces
change. The Read the Docs agent page links to this canonical skill; avoid
maintaining an independent copy of its workflow there.
