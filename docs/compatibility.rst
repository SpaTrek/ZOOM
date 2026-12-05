Tutorial compatibility and validation
=====================================

These corrections target the interface documented for the FG2 example and the
code at commit ``795a392``. They do not replace the PLS permutation statistic:
``zoom/pls_tool.py`` is unchanged.

Corrections
-----------

* ``group_bh`` returns adjusted p-values of one when there are no raw
  discoveries, handles string groups without discoveries, and bounds adjusted
  values to [0, 1]. Its ordinary-case weighting and string significance flags
  are retained. Missing group labels or invalid p-values raise explicit errors.
* ``compute_gss(adata, d=50, n_jobs=-1)`` initializes missing ranks, neighbors
  and gene metadata. Existing graphs are reused and ranking respects ``n_jobs``.
  Its formula is unchanged when supplied the same ranks and neighbor graph.
* ``ZOOM_SC`` accepts raw or previously computed GSS inputs, aligns genes and
  DS by name, and constructs missing ``gss_max`` metadata. Region labels are
  aligned before PLS. Missing DS is reported instead of silently fabricated.
  GSS is retained in ``adata.layers['gss']`` with ``adata.X`` referencing the
  same matrix. Reconstructing from the object's AnnData or a saved h5ad reuses
  the cache, and cached inputs skip raw QC even with ``processed=False``.
  Repeated scoring with different gene sizes does not calculate GSS again.
* ``test_gene_size`` implements the tutorial's ranking and union of positive
  and negative gene sets using the existing fixed-component CV routine.
* ``get_SBP_score`` accepts ``min_score`` and exposes ``norm_score`` and
  ``sig_score`` via ``obs`` while retaining ``SBP_scores``. GSEA adds
  ``p_perm_fdr`` and stores its return value in ``gsea_res``.
* Medial-wall resources use the neuromaps cache or an explicit index-file
  directory. Indices use a full integer range. Path objects and bilateral
  single-array GIFTI files are supported by the loaders.
* Donor-region enrichment no longer references undefined row/column variables.
  Zero enrichment and donors without significant cells now have explicit rules
  documented in the single-cell tutorial. DEG output is the significant versus
  non-significant contrast, named ``Deviation`` as in the tutorial; groups
  lacking enough cells for either side are skipped.
* Package installation declares its Python dependencies, and the R launcher
  checks resources and stops on failed stages instead of reporting success.

Cases requiring explicit input or documentation changes
-------------------------------------------------------

* Import classes with ``from zoom import ZOOM, ZOOM_SC``. No global ``core``
  module is installed, which would conflict with unrelated packages.
* ``fetch_atlas('HCP-MMP', image=..., info=...)`` wraps local abagen-compatible
  atlas inputs. A verified automatic donor-specific HCP-MMP download and
  matching metadata are not supplied. Calling it with only the atlas name
  produces an actionable error; it never substitutes a different parcellation.
* Supply ``DS=hcp_ds`` from ``abagen_ctx``, or a gene-indexed ``GENE_STATS`` table
  containing DS. Single-cell data alone cannot recover cross-donor stability.
* ``gss_limit`` was documented but never applied in the published computation.
  It remains inactive and now emits a deprecation warning if explicitly passed;
  introducing a cap would change the scoring method.
* ``run_hdWGCNA_py`` requires an explicit script directory or ``ZOOM_R_SCRIPTS``.
  The three expected scripts are not in this repository. The paper's separate
  consensus-analysis script is not interchangeable with those command-line
  scripts, and the full R workflow has not been validated by these fixes.
  Copies of the original external scripts fail an R parse check at their
  ``if is.na(...)`` statements, and also need separate variable/type corrections;
  merely configuring their directory does not repair that external R pipeline.
* Existing defaults ``GSEA(min_size=30)`` and ``downstream_ans(flag_region=True)``
  are retained and documented correctly. Set the desired values explicitly.
* The new gene-size method follows the written procedure, but its output has
  not reproduced the historical Q2 table: at 14 fixed components and 101
  repeats, sizes 30/40 yield 0.740013/0.753935, versus 0.769825/0.822449 in the
  table. Its original implementation/settings were not recovered. This
  diagnostic does not change the component count or the scoring gene-set size.

Validation scope
----------------

Run the offline suite from the repository root:

.. code-block:: bash

   python -m pip install .
   python -m unittest discover -s tests -v

The suite uses synthetic inputs and covers GBH boundaries and a frozen baseline,
raw/precomputed GSS, serial/parallel consistency, file paths, region/gene
alignment, scoring, gene-size evaluation, GSEA, DEG, region enrichment, and
resource-launcher failure handling. Surface downloads and R execution are
mocked; they are not claims of an executed AHBA or hdWGCNA workflow.

An additional comparison against ``795a392`` found identical GSS, PLS metrics,
gene weights/signs and single-cell scores on a small synthetic dataset with
14 fixed components. Thirty random ordinary-case GBH comparisons preserved
decisions, with adjusted p-values equal to the old output clipped to [0, 1].
Rechecking 6,000 previously saved real cell scores also preserved GBH decisions.

The full FG2 workflow was then rerun on 497,783 cells and 7,773 genes, using
14 fixed components, 101 prediction repeats, 1,000 saved spatial permutations
and 46 allocated CPUs. It finished in 9 minutes 49 seconds. PLS reproduced
r=0.8020500907513676, Q2=0.6419170826488139 and permutation p=0.001. Gene-contribution
values differed from the saved reference by at most 9e-16. With the tutorial's
35-gene setting, 7,790 cells pass GBH and 3,678 also pass norm_score > 3, with
zero changed display flags. Scores differ from the saved CSV by less than 5e-7.
The gene-size diagnostic discrepancy reported above remains separate from
these successfully reproduced core results.

The fsLR 32k neuromaps medial-wall mask also matches all 2,796 indices in the
original left-hemisphere file. For exact reproduction of other existing spatial
surrogates, reuse their original indices or already generated permutations.
Existing GSS was reused; neither full GSS recomputation nor component
reselection was performed. That validation passed the initial 31 tests.

The GSS cache regression adds six tests; the current 37-test suite passes
locally and on the server. An additional FG2 check used a 6,000-cell subset,
7,773 genes, 1,000 saved permutations and 46 CPUs, retaining the 14-component
gene contributions. Scores at gene sizes 35 and 40 are exactly equal before
and after this cache fix. Scoring 35, then 40, then 35 again, reconstructing
from the object's AnnData, and saving/reloading h5ad all preserve the GSS
matrix and reproduce the corresponding scores and significance flags.
No GSS, ranks or neighbors were recalculated. The repaired-path check took
2 minutes 14 seconds. Sphinx HTML builds with warnings treated as errors.
