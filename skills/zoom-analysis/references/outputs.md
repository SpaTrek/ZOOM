# Verification and delivery

For the CLI, inspect `run.json`, gene contribution/null tables, optional CV
predictions, and cell scores. The Python recipe writes `analysis.json` with
`core_complete` only after its core stages finish. Neither record establishes
completion of optional downstream stages.

Check retained region/gene/cell counts, identifier alignment, finite fitted
statistics and the expected number of null maps. Confirm that the selected
component count and requested scoring settings were used. Compare repeated
scoring on the same GSS cache when investigating reuse; do not recompute GSS
just to change gene count or scoring direction.

## Interpretation

* `PLS_p_perm` uses surrogate-target fits scored against the original observed
  phenotype. Preserve and report this definition.
* Gene `p_perm`, within-cell `p_perm` and pooled cell `pval` have different null
  comparisons. Cell `p_adj` corrects pooled `pval` by default.
* `group_bh` uses group-dependent weighting; alpha affects those weights.
  Recompute correction when changing alpha. No discoveries is a valid result.
* Select cells numerically using `p_adj < alpha` and `norm_score > min_score`.
  The `p_fdr...` columns contain strings; `astype(bool)` treats both `'True'`
  and `'False'` as true. An unselected `sig_score` is NaN by design.
* A finite-null estimate of zero means no counted exceedance. A small execution
  check is not the final inferential analysis, and subset cell scoring may differ
  from a full-reference run.

## Deliverables

Provide executed commands/scripts and the resolved configuration; numerical
tables and appropriate figures; a stage report with completed/failed/skipped
states; and a concise scientific interpretation consistent with those results.
For each omitted stage, state the missing prerequisite or resource limit.

Record the ZOOM commit, environment/package versions, source URLs/DOIs, downloaded
versions/checksums, input-space information, masks, AHBA processing settings,
reference annotations, null method/geometry/count/seed, CV design, gene metric,
gene count, directions, correction groups/alpha and display threshold. Record
downloaded inputs separately from locally generated preparation products.

Include a methods draft and cite [Nie et al., Nature Methods (2026)](https://doi.org/10.1038/s41592-026-03348-8),
the references actually used, and the selected preprocessing/null methods.
The tutorial's [references](https://zoom-tutorial.readthedocs.io/en/latest/references.html)
provide the method citations. Associations do not establish cellular causality.

For published-figure reproduction, use the analysis repository's `paper/`
entry points and read `PROVENANCE.md`/`VALIDATION.md`. Replotting Source Data or
cached outputs does not validate every upstream calculation. Report any known
provenance differences relevant to the requested figure.
