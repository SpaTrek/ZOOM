# Input routing and spatial correspondence

## Prepared regional data

Use labeled CSV files with a header and the identifiers in the first column:

| Input | Rows | Columns |
| --- | --- | --- |
| `expression.csv` | Regions | Genes |
| `phenotype.csv` | Regions | One measurement or statistic |
| `nulls.csv` | Regions | Surrogate phenotypes |
| `DS.csv` | Genes | A numeric `DS` column |

Names are examples, not promised filenames in a download. Confirm unique
identifiers, finite retained observations and agreement with the intended
atlas. CSV row labels do not establish anatomical registration. Preserve
leading zeros with string identifiers consistently across matrices; the CLI
does this automatically. Each input phenotype must vary across retained regions.

DS is cross-donor differential stability of regional expression. A `ZOOM_SC`
analysis needs matching DS, either supplied explicitly or stored in the
gene-indexed `adata.uns['GENE_STATS']`. Do not derive it from single-cell RNA or
replace missing DS with a constant. Gene-only `ZOOM` does not require DS.

For regional phenotypes without null maps, use `zoom.generate_nulls`. BrainSMASH
requires an aligned distance matrix, MSR a spatial weight matrix, Eigenstrapping
matching eigenmodes/eigenvalues, and spin spherical coordinates/hemisphere codes.
Read the [modular guide](https://zoom-tutorial.readthedocs.io/en/latest/user_guide/modular_inputs.html)
for backend-specific geometry. There is no scientifically valid universal null
method for an arbitrary unlabeled CSV. Do not substitute independent shuffling
for a requested spatial-null test.

## Registered surface GIFTI

`zoom.prepare.process_SBP` parcellates a surface map and generates surrogates.
It needs a matching surface parcellation, atlas, density and hemisphere. The
current interface accepts left hemisphere or both hemispheres; it has no
standalone right-hemisphere mode. Paired inputs must have a known left/right
order. Use the matching medial-wall mask and record it with the spatial settings.
The default AHBA recipe retains left cortical regions after donor mirroring;
confirm the final modeled domain even when the supplied map covers both sides.

## Volumetric NIfTI and CIFTI

`zoom run` consumes prepared CSV matrices. It does not register, resample or
parcellate NIfTI/CIFTI directly. Establish the volume template/affine or CIFTI
brain-model axes and the anatomical domain. Use an appropriate, documented
preparation tool to create a registered regional phenotype, then validate labels
and coverage against the expression reference. Surface projection requires a
justified transform and interpolation method. A filename or matching matrix
shape alone is insufficient evidence of a common space.

Retain the transformation/parcellation code, masks and parameters. A thresholded
statistical image may have discarded observations needed for spatial inference;
request the unthresholded statistic map when available and clarify what zero
and missing values mean. Do not invent missing regions or silently replace them
with zeros to pass validation.

## Single-cell reference

An h5ad has cells in rows, genes in columns and unique identifiers. Reuse a named
`gss` layer. With cached GSS, either value of `processed` skips raw QC; without
the layer, `processed=True` skips raw QC but still computes GSS. It does not
declare X to be GSS. For known legacy objects whose X already contains GSS,
explicitly restore that layer before reconstruction; do not do so for raw RNA.

Check annotation columns for the requested analysis: `Subcluster` for the FG2
group correction, `Cluster` for within-class contrasts, and appropriate region,
dataset and donor identifiers for anatomical enrichment. UMAP coordinates are
optional for computation. Adult cortex is the study reference's domain; use a
matching reference for another species, tissue or developmental period.
