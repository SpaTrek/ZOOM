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
* Standard public reference split: `adata_ctx_gss.h5ad` (adult human cortical
  single-cell reference with precomputed GSS, ~21 GB), `sc_metadata.csv` and
  `Single-cell-source-data.xlsx` are hosted on Figshare `34697061`; published
  neuroimaging maps and surface templates come from `neuromaps`; regional AHBA
  expression and differential stability (`DS`) are prepared with
  `zoom.prepare.abagen_ctx` using donor-specific HCP-MMP parcellations from
  Figshare `6852911` (or another matched parcellation). Legacy `paper/` scripts
  reference `dataset_reannot/adult_ctx_gss.h5ad` for the same cortical GSS file.
* For leave-one-donor-out (LODO) AHBA analyses, pass `exclude_donors=[donor_id]`
  to `zoom.prepare.abagen_ctx(atlas=..., atlas_info=..., data_dir=...)` so
  donors are removed before probe selection while preserving donor-ID mappings,
  align phenotype/null rows to the retained `expression.index`, and pass each
  fold's recalculated `DS` to `ZOOM_SC(..., DS=ds)` instead of a fixed 6-donor
  `DS`.
* Preserve the current PLS permutation statistic, which scores surrogate-fit
  predictions against the original observed phenotype, unless the user requests
  a separately documented methodological change.
* Keep study presets distinct while allowing user-driven parameter sweeps: the
  FG2 tutorial uses 14 fixed components and negative-pole 35-gene scoring; the
  paper's archived FG2 analysis uses 30 genes; Supplementary Data Table 3 lists
  phenotype-specific main settings (e.g., OPRM1: 11 components, 30 genes);
  Supplementary Fig. 8 robustness and LODO benchmarks used 10 fixed PLS
  components and 300 genes (`VIP`) for controlled comparison across phenotypes
  (users may also sweep other component counts via `cv_PLSR` or gene-set sizes
  by re-calling `get_SBP_score` on the same cached GSS); and the README's ΔMT
  example is separate.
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
