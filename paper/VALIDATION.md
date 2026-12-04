# Validation record

Audit date: **5 December 2026**. The computational checks ran inside the author's allocated Jupyter-CPU session, with 46 available CPUs. Each submitted check had a 55-minute wall-time limit. The input research directory and installed environments were not modified.

## Numerical reconstruction

The following comparisons used the archived analysis inputs and the publisher's final Source Data workbooks. The pass criterion is maximum absolute difference no greater than `1e-6`.

| Check | Comparison | Maximum absolute difference |
| --- | --- | ---: |
| Fig. 3a | 147 subclusters × 8 phenotype summaries | `9.99e-15` |
| Fig. 2d | 7 simulated tasks × 6 single-cell methods | `9.77e-15` |
| Fig. 2e | 7 simulated tasks × 3 cell-type methods | `7.11e-14` |
| Fig. 2g | 36 receptor/method combinations × mean and CI bounds | `2.55e-15` |
| Supplementary Fig. 5a–e | Five strata, each 36 combinations × 3 statistics | `1.03e-15` or smaller |
| Fig. 4d | ES, NES, nominal P and FDR for two displayed Car3 terms | `8.88e-15` |
| Extended Data Fig. 5b | The same four statistics for the displayed PVALB term | `4.22e-15` |
| Fig. 2c simulation inputs | 137 parcels × 3 generated phenotypes | `9.77e-15` |
| Extended Data Fig. 3c inputs | 137 parcels × 7 generated subcluster phenotypes | `9.99e-15` |

The checks in `checks.py` reproduce the first seven comparisons, with simulation generation validated separately during the audit. These are comparisons of numerical outputs, not assertions of pixel-identical layouts.

## Rendering and regression checks

- All **46 Source Data-only panel entry points** executed successfully.
- The download command fetched all 11 publisher archives into an empty directory; every SHA-256 matched the audited copy.
- All R scripts parsed successfully. The common surface renderer passed a synthetic GIFTI test that included an unassigned vertex.
- The initial complete registry run completed **61 of 92 entry points**. The other 31 initially lacked input assets or generated plotting files. Surface-mesh preparation and Supplementary Fig. 8 metric generation subsequently completed; a full rerun of those dependent panels remains outstanding after SSH connectivity was interrupted.
- The actual RNA/GSS export was checked with both CSR and CSC storage and deliberately reordered cell identifiers.
- Parallel scDRS scores match scDRS 1.0.2 serial scores, including the raw and normalized control matrices, with and without covariate correction.
- Identifier alignment, output isolation, undefined-versus-zero F1 behavior, and all 31 notebook code cells were checked by `paper/tests/test_reproduction.py`. All six regression tests passed.
- Representative Source Data plots and author-PDF panel crops were visually inspected. A heatmap colorbar overlap and experimental-axis labels were corrected during inspection.
- Twelve original author-panel assets were extracted, rendered, visually inspected and copied through the asset interface. The complete Supplementary Fig. 5 notebook also executed in a fresh Python namespace. Nine panels affected by the final layout/label corrections were rerun successfully.
- The animal-statistics script subsequently ran locally with R 4.4.1, afex 1.5-1 and emmeans 1.10.6. Omnibus tests for Fig. 5d/e and the illuminated interval of Fig. 5f agree with the caption at its reported precision; Fig. 5d's group contrasts also agree. Several Fig. 5e/f post hoc values still require the original comparison specification.

## Remaining limitations

1. The Figshare DOI could not be verified as a complete public download. The file contract must be compared with the actual public archive.
2. The final-figure PDFs support extraction of original illustrations, microscopy and representative traces. These assets still need to be distributed with the data or extracted with the provided script. Retaining an original asset is logged separately from recomputing statistics.
3. The exact mouse-atlas cell export was not located. The original mouse panel can be retained explicitly, but this does not recreate its underlying expression/UMAP data.
4. The server R executable did not load the complete original R library. Its initial BLAS-library lookup was resolved within the isolated task directory; package loading then stopped at a missing `lattice` dependency. Network export, R comparator fitting and UCell regeneration have not been validated to completion. The separate local animal-statistics check does not certify that server environment.
5. The parameter and missing-value differences in [PROVENANCE.md](PROVENANCE.md) remain unresolved. In particular, the reconstructed Supplementary Fig. 8 values do not reproduce the historical manual missing-value mask.
6. Full atlas integration, all 100 null-model fits, all parameter sweeps and de novo consensus-network construction were not repeated. A fresh conda installation was not tested end-to-end. Cached-data rendering and bounded numerical checks must not be represented as certification of those complete upstream pipelines.
