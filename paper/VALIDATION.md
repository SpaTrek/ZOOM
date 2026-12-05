# Validation record

Audit date: **5 December 2026**. Server checks used the allocated Jupyter-CPU session with 46 available CPUs and a 55-minute limit per submitted run. Original research inputs and shared environments were not modified. The resumed audit excludes **Fig. 5 and Extended Data Fig. 6**. A machine-readable record is available in [validation_summary.json](validation_summary.json).

## Numerical reconstruction

These comparisons used archived analysis inputs and the publisher's final Source Data workbooks, with a maximum absolute tolerance of `1e-6`.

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

`checks.py` covers the first seven comparisons; simulation generation was checked separately. These are numerical comparisons, not assertions of pixel-identical layouts.

## Rendering and R checks

- All **75 non-experimental panel entry points** executed successfully, including the surface panels, Supplementary Fig. 8 and the three network entry points. Fig. 1, Extended Data Fig. 1a and Extended Data Fig. 2a retain explicitly identified original illustrations.
- All **46 Source Data-only entry points** passed in the earlier audit. All 11 publisher archives were downloaded into an empty directory and matched the audited SHA-256 checksums.
- The network exporter regenerated TOM edges and the M6 network PDF from archived hdWGCNA objects. A slash in `L5/6 IT Car3-M6` required creating the output subdirectory. Network rendering follows the original within-module hub links and weight-dependent opacity; seeded display sampling and label placement do not claim pixel identity.
- The working server R environment is R 4.2.1 with Seurat 5.1.0, hdWGCNA 0.4.5, WGCNA 1.73, UCell 2.2.0, VAM 1.1.0 and Matrix 1.6-5. Network export, receptor scoring and the seven-pathway UCell script executed in this environment.
- Receptor UCell scores for six 30-gene signatures and 512 sampled cells match the archive within `5.00e-16`.
- VAM squared distances for the same six signatures and **all 520,013 reference cells** match within `4.73e-11`. A smaller-cell check was unsuitable because VAM estimates gene variance from the supplied population. Gamma-CDF fitting was skipped in this distance-only validation; it does not change the squared distances used by the benchmark.
- Correctly aligned pathway scores **do not match** the historical table. On 512 cells, reproducing the old gene-label assignment matches all seven cached columns within `4.95e-8`, while correct identifiers give differences of 0.263–0.394. Fig. 3f, Extended Data Fig. 4d and the pathway-correlation analysis in Fig. 3d require reassessment; see [PROVENANCE.md](PROVENANCE.md#pathway-score-gene-identifiers).

## Modular spatial and AHBA interfaces

- On real FG2 inputs, default spin phenotypes and surrogate values are unchanged from the prior implementation. BrainSMASH Base (137 parcels), BrainSMASH Sampled (29,696 valid surface vertices), Moran randomization (137 parcels), Eigenstrapping (100 surface modes), and fsLR 4k spin each feed successfully into the fixed **14-component** PLS model.
- Each real-data adapter check used four permutations and one five-fold prediction repeat. These are bounded execution checks, not estimates of final inferential significance or a repeat of the 1,000-permutation benchmark.
- Tests compare BrainSMASH and Moran outputs with their upstream implementations. Eigenstrapping tests compare against independent upstream execution with its omitted rotation seed supplied, check repeatability and serial/parallel agreement, and preserve the observed value distribution when resampling is enabled.
- The paper's individual null-fit entry point also completed Spin, BrainSMASH and Eigenstrapping runs with four permutations and 7,773 gene weights. Dense vertex-level Moran eigendecomposition was not repeated; the parcel-level backend was exercised above.
- Complete raw AHBA processing ran with published defaults, without mirroring, and with donor 9861 excluded before probe selection. The outputs contained 137 × 7,973, 129 × 8,005 and 150 × 8,047 region/gene entries, respectively.
- The default result contains the archive's 7,773 genes plus 200 genes removed by the later single-cell intersection. All 137 regions and common expression values match exactly. Differential stability for all 15,946 common genes also matches exactly. The larger pre-intersection gene count is not a baseline mismatch.
- The standalone modular-input notebook executed from a fresh namespace with all four backends. The optional raw AHBA cell is disabled in that small example; the real AHBA checks above validate that separate stage.

## Regression and documentation

- All 48 package regression tests passed on the server with all optional spatial dependencies present.
- Six paper regression tests cover identifier alignment, output isolation, actual RNA/GSS layers, undefined-versus-zero F1, serial/parallel scDRS parity with and without covariates, and all 31 clean paper notebooks.
- The Sphinx documentation builds with warnings treated as errors. Source Data plots, retained assets and generated network figures were visually inspected.

## Package installation and CLI

- The package and all optional spatial dependencies install in an isolated Python 3.11 environment; `pip check` reports no dependency conflicts. The modular-input notebook also runs outside the source checkout using the installed package.
- Five additional CLI tests exercise both installed entry points (`zoom` and `python -m zoom`), VIP/RC/PLS1 agreement with the Python API, cross-validation, cell scores, GSS persistence across gene-size changes, numeric CSV identifiers, missing unused rows, and protection of existing results. These extend the 48-test package suite to 53 tests.
- On the allocated server, the installed CLI completed real FG2 checks with 137 regions, 7,773 genes, 512 reference cells, eight spatial-null maps and the fixed 14-component model. Both 30- and 35-gene runs reused GSS, retained identical gene-contribution tables and preserved the input h5ad. The first run also completed one five-fold prediction repeat. Both runs used the 46-CPU allocation and together took 36 seconds, excluding input preparation.
- These small CLI runs verify execution and cache reuse; they do not replace full-cell scoring or the planned permutation count for inference. The CLI retains the existing PLS permutation-scoring definition.

## Remaining limitations

1. Completeness of the public Figshare archive has not been established against the file contract. Original illustrations also need distribution with the data or extraction using the supplied script.
2. The pathway gene-label mismatch and other parameter/missing-value differences in [PROVENANCE.md](PROVENANCE.md) remain unresolved at the publication level. Supplementary Fig. 8 preserves computed values rather than reproducing the historical manual missing-value mask.
3. Full atlas integration, all 100 null-model fits, all parameter sweeps, de novo consensus-network fitting and preservation were not repeated. A fresh full paper environment was not installed end-to-end. Cached rendering and bounded checks do not certify these stages.
4. Experimental panels are outside the resumed audit. Earlier animal-statistics findings remain in the provenance record without further analysis.
