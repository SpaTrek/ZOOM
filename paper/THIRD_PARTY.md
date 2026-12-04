# Third-party code

- `reproduction/scdrs_parallel.py` adapts the scoring routine in [scDRS 1.0.2](https://github.com/martinjzhang/scDRS). The original notebook's direct sparse-column indexing is retained; control-set selection, normalization and empirical probabilities use the pinned upstream helpers. The MIT notice is preserved in [licenses/scDRS-MIT.txt](licenses/scDRS-MIT.txt). Tests compare serial upstream and parallel results with and without covariate adjustment.
- `R/comparator_helpers.R` adapts [VAM's Seurat wrapper](https://github.com/cran/VAM/blob/master/R/SeuratWrapperForVAM.R) for the study's Seurat 5 objects. Copyright Dartmouth College; GPL-2.0-or-later. That file retains its upstream license, supplied in [licenses/GPL-2.0.txt](licenses/GPL-2.0.txt).
- Other dependencies are imported rather than vendored and retain their respective licenses. Original author artwork and experimental images are research assets, not newly generated program output.
