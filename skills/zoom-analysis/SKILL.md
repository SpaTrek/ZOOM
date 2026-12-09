---
name: zoom-analysis
description: Run ZOOM imaging-transcriptomics from a spatial brain phenotype or prepared regional inputs, obtain matched public reference data, and produce reproducible gene and single-cell results. Use for ZOOM analyses and FG2 tutorial reproduction, including spatial-null preparation and GSS reuse.
license: MIT
metadata:
  version: "1.0"
---

# ZOOM Agent Skill

Analyze a registered spatial brain phenotype using the maintained ZOOM Python
package. Work in the user's analysis directory, with separate input/cache and
output paths. Resolve this skill's `references/` and `scripts/` relative to this
file, including when the skill has been installed outside the repository.

## Establish the analysis

Identify the phenotype file, spatial domain, atlas/space, resolution or surface
density, hemisphere, region labels, and meaning of positive values. Read reliable
metadata first; ask together for essential information that remains unknown.
A regional measurement or statistic map is sufficient when matching references
and geometry can be obtained. Subject-level MRI preprocessing is a separate task.

Read [inputs.md](references/inputs.md) for the route matching the actual input.
Prepared labeled CSV and registered GIFTI workflows use existing ZOOM interfaces.
NIfTI/CIFTI inputs require an explicit, independently checked preparation step;
do not describe those formats as accepted directly by `zoom run`.

Preserve the user's null method, AHBA recipe, reference, parameter choices and
resource limits. For unspecified settings, select a documented protocol and
record the rationale before expensive computation. Fourteen components and
35 negative-pole genes belong to the FG2 tutorial, not to every phenotype.

## Obtain references and prepare the environment

Read [data.md](references/data.md). Follow the article's Data Availability,
prefer an appropriate processed reference, and reuse validated local files.
Figshare `34697061` hosts the adult cortical single-cell GSS reference
(`adata_ctx_gss.h5ad`, ~21 GB), `sc_metadata.csv` and
`Single-cell-source-data.xlsx`; fetch published brain maps and surface templates
from `neuromaps` and prepare regional AHBA expression/DS with
`zoom.prepare.abagen_ctx` (using donor-specific HCP-MMP parcellations from
Figshare `6852911` when reproducing the HCP-MMP cortical workflow).
The bundled Figshare helper lists versioned metadata and downloads selected
files with size/checksum verification (falling back to `supplied_md5` when
Figshare leaves `computed_md5` empty on large uploads). It does not assume an
archive is complete.
On an access failure, report the failing URL/status and use another documented
public source or a user-supplied local copy. An HTTP error in one environment
does not establish that the dataset is private or unavailable to everyone.

Check required disk space, memory and the CPU allocation before large downloads
or calculations. Follow the user's runtime/download limits. A public raw atlas
can be prepared with the documented APIs, but record its provenance and any
differences from the processed study reference. Cell populations and anatomy
must match the biological question; adult cortical data do not supply a
cerebellar, subcortical or developmental reference.

Install `https://github.com/SpaTrek/ZOOM` in a dedicated environment and record
its commit. The tutorial repository `ShuyangNie/ZOOM` retains historical source
and is not the installation target. Python 3.9 and 3.11 are tested; optional
null backends have additional dependencies. See the installation tutorial.

## Execute the analysis

Read [workflow.md](references/workflow.md) for executable preparation and analysis
recipes. Use the package's CLI/API for scientific calculations. Save any
task-specific preparation code and parameters alongside the results.

* Align regions and genes by identifiers. Spatial resampling is not registration.
* Generate surrogates for the user's phenotype with matched geometry and mask.
  FG2 null maps are valid only for their original FG2 analysis. Geometry or spin
  indices can be reused when their domain/order is unchanged.
* Use fixed components when specified. For a new phenotype requiring selection,
  use the existing Python CV interface and record its candidate range/repeats.
  Preserve the published null-scoring definition; do not change the algorithm
  to obtain a preferred result.
* Reuse `adata.layers['gss']`. Changing the gene count on the same `ZOOM_SC`
  object requires only another scoring call. Save a new h5ad for later sessions.
* Run the requested gene, cell and applicable downstream stages. Gene-set
  enrichment requires a versioned gene-set library; anatomical/donor analyses
  require matching annotations. Report missing prerequisites for an individual
  stage and continue independent, supported stages.
* Honor CPU affinity/scheduler limits and limit nested BLAS threads. A short
  cell/null subset is an execution check; retain the full planned settings for
  inference. If a stage exceeds the user's budget, preserve completed outputs
  and report that stage as incomplete instead of silently reducing inference.

For exact tutorial reproduction, retain **FG2, 14 fixed components, VIP,
negative pole, 35 genes, group BH, Subcluster, alpha 0.1 and min_score 3**.
To reproduce Supplementary Fig. 8's robustness and leave-one-donor-out (LODO)
benchmark settings, use **10 fixed components and 300 genes (`VIP`)**, run
`zoom.prepare.abagen_ctx(..., exclude_donors=[donor_id])` per held-out donor,
and pass each fold's recalculated `DS` to `ZOOM_SC`; for exploratory sensitivity
analyses, users are encouraged to also test alternative component counts or
gene-set sizes. The archived paper's 30-gene FG2 settings, Supplementary Data
Table 3 phenotype-specific main settings, and the README's ΔMT example are
distinct.

## Deliver and verify

Read [outputs.md](references/outputs.md). Check actual output files and retained
dimensions, then provide results, plots appropriate to available annotations,
the executed code/configuration, input/version records, and methods/citations.
Distinguish numerical checks, scientific inference and interpretation. Record
completed, failed and omitted stages; do not infer successful analysis from a
successful installation or an existing archived plot.

An analysis request does not request repository changes, publication, or upload
of the user's imaging inputs. Keep those actions within the user's stated scope.
