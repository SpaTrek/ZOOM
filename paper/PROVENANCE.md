# Parameter and data provenance

These notes distinguish verified reconstruction from unresolved differences between the final article, archived analysis files and exploratory notebooks. They do not change the published PLS permutation-scoring definition.

## Verified corrections

- **Receptor-expression export:** `Revision/Receptor.ipynb`, cell 52, extracted `gss_values` but wrote `X_values` into all six columns labeled `_gss`. The new exporter reads `X` and `layers['gss']` independently from the h5ad file. With actual GSS, all six receptor correlations and their intervals, across all cells and all five superclusters, match the published Source Data to numerical precision. No clipping or fitted transformation was required.
- **GSEA gene-set universe:** the exploratory batch cell used sizes 10–200, whereas the final plotting cell used 50–300. With 50–300, seed 123 and 1,000 permutations, ES, NES, nominal P and native GSEA FDR agree with the displayed Car3 and PVALB results. The smaller universe changes FDR even when a selected term's ES and NES remain unchanged.
- **Cell identity and labels:** all matrices are aligned by cell or parcel identifier. The historical output aliases `Astro`, `Chnc`, `Micro`, `Oligo`, and `Vasc` are retained when comparing the 147-subcluster heatmap. `Oligo + VLMC` is retained as the Source Data task label; the target cell annotations include the vascular-associated group.
- **Workbook sections:** mean-expression and expression-fraction blocks are parsed separately. Null-quantile Source Data are already on the negative-log10 scale and are not transformed twice.
- **Benchmark ranks:** the number of highest receptor correlations is calculated from the six published benchmark tables instead of being entered as constants.

## Parameters requiring author resolution

### Pathway-score gene identifiers

The historical `DEG/GMT/UCell_sc.R` replaces the Seurat counts layer with the transpose of `dataset_reannot/gss.mtx`, then assigns the Seurat object's existing gene names by position. The Seurat and GSS references contain the same 7,773 genes in **different orders**. After excluding `Class == "Misc"`, their 497,783 cell identifiers and order agree. The first 128 rows of the archived Matrix Market file agree positionally with the current h5ad GSS values within text-export precision.

In a 512-cell diagnostic retaining the complete gene universe, assigning the old Seurat gene order without reordering the GSS values reproduces all seven archived pathway columns to a maximum absolute difference of `4.95e-8`. Using the correct h5ad gene identifiers instead produces maximum differences of 0.263–0.394 across the seven pathways. This identifies a gene-label mismatch in the historical pathway calculation; it is not a UCell sampling effect.

The archived pathway table supplies **Fig. 3f and Extended Data Fig. 4d**. The pathway-correlation block in **Fig. 3d** must also be reassessed using correctly aligned scores; its published workbook remains the input for historical replotting. The new exporter and `R/pathway_scores.R` retain explicit matching gene/cell identifiers. The diagnostic positional relabeling is not used by the released calculation. Archived plots remain available for comparison, but these pathway panels are not certified as numerical reproductions of a correctly aligned analysis. This check does not establish an effect on the separate FG2 PLS, GSEA or cell-enrichment results.

### FG2/SVG gene-set size

The archived negative-direction FG2 result is reproduced with **14 PLS components and 30 genes**. The resulting 95th-percentile cell-subcluster summaries agree with the published Fig. 3a data. Supplementary Table 3 instead lists **250 genes** for SVG. `parameters.json` records both values under separate keys. A 250-gene rerun is a parameter comparison, not an established reconstruction of the archived 30-gene result. The tutorial's 35-gene example is separate again.

The full FG2 model retains 14 components. Supplementary Fig. 9 historically reselects components for each candidate gene subset; that diagnostic has its own function and does not silently replace the full-model setting.

### Receptor component counts

The archived receptor benchmark assigns 7 components to GABRA5 and 11 to CNR1. Supplementary Table 3 lists 11 and 7, respectively. The benchmark reconstruction reads the archived score matrices, whose correlations match the article. The two parameter records are exposed explicitly for future refitting.

### Supplementary Fig. 8 significance entries

The historical `Revision/Validation.ipynb` assigns `NaN` to the F1 and ITGA11-effect rows for the first six leave-one-donor-out settings immediately before plotting (`key_finding.iloc[2:4, 0:6] = np.nan`). Its caption interprets missing values as no significant Car3 cells.

The available archived probability matrices instead produce small, nonzero overlaps under the recorded `p_adj < 0.1` rule. The regenerated Car3 F1 values span approximately 0.0016–0.0060 across those six settings. The new code preserves these computed values, exports significant-cell counts and uses `NaN` only when a metric is undefined. It does **not** certify that the displayed missing-value pattern has been reproduced. The final generating files or the intended additional exclusion rule are still needed.

The sensitivity analyses also use their original 300-gene baseline and 10-component VIP model. These settings must not be confused with the main FG2 analysis.

The exploratory leave-one-donor-out cell additionally builds native atlas filenames by enumerating the shortened donor list. Removing a donor can therefore shift the association between remaining donor IDs and native images. The new `abagen_ctx` interface accepts the original donor-ID-to-image dictionary and applies exclusions without renumbering it. It has not been established whether the archived sensitivity outputs were produced by that exploratory cell; no numerical correction to those outputs is inferred from code inspection alone.

### Spatial-null regeneration

The public adapters retain the default spin output exactly in the tested FG2 case. They explicitly propagate seeds to BrainSMASH and Moran randomization. Eigenstrapping 0.1 omits its per-surrogate random state when rotating modes; a local subclass supplies that argument to the same upstream rotation function. Independent upstream execution with the argument supplied agrees with the adapter, including serial/parallel agreement. This makes new runs reproducible but does not recreate an uncontrolled historical random stream. Published archived null maps remain the reference for exact figure reconstruction.

### Figure labels and archived exploratory code

- The Fig. 2d caption describes a 0–1 margin scale, but the published numerical tables and archived scoring functions contain untransformed standardized target margins. Replots retain the published numbers, including negative values.
- Extended Data Fig. 1e is labeled 150 genes in the author's final figure file, while its caption lists 100 genes for that position. The plotting entry point uses the published sheet without inferring a new gene-size label.
- The null-generation notebook contains multiple procedures that write the same null-map filenames. Regeneration should start from the released final null maps until the generating procedure has been uniquely established.
- The R null-comparator scratch code selects positive genes in file order, while the Python code ranks them by permutation probability and VIP. This archival inconsistency is not silently presented as a uniform benchmark procedure. The published probability matrices support exact figure reconstruction; a complete raw rerun requires that choice to be resolved.

## Scope of reconstruction

The animal-analysis script reproduces the reported omnibus ANOVAs for Fig. 5d and 5e. For Fig. 5f, restricting the omnibus test to the illuminated interval, minutes 5–8, reproduces its reported degrees of freedom, F statistics and P values. The plotted time course still contains all 12 minutes. The standard estimated-marginal-mean contrasts implemented here reproduce the Fig. 5d comparisons, but do not reproduce all reported post hoc values for Fig. 5e/f. The original Prism project or its precise comparison specification is needed before those contrasts can be certified; no alternative test is selected solely to obtain a matching P value.

The resumed audit excludes Fig. 5 and Extended Data Fig. 6; the preceding experimental record is retained without further analysis. The released cell annotations, UMAP coordinates, regional expression matrices and archived sensitivity runs are explicit inputs. Plotting them is distinct from rerunning atlas integration, all spatial nulls or all upstream network fits. Original figure assets are preserved as assets and remain distinguishable from recomputed statistical panels. Public archive completeness, pathway gene identifiers and the other differences above must be resolved before certifying reproduction from public downloads alone.
