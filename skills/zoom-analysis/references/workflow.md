# Executable workflow routes

Install the current analysis package in a dedicated environment. Record the
checkout commit and actual installed import path; a package version alone may
cover several development commits. Inspect `python -m zoom run --help`.

```bash
python -m pip install /path/to/ZOOM
python -m pip check
```

Install `.[spatial]` for BrainSMASH/MSR or `.[eigenstrapping]` for Eigenstrapping
from that checkout when requested. For Python execution, set these before
starting the process and obtain workers with `available_cpus(-1)`:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

## Prepare the user's surface phenotype

Adapt the paths and spatial settings to the verified input. This example is a
left fsLR 32k map; it does not establish compatibility for an arbitrary image:

```python
from zoom.prepare import process_SBP

phenotype, nulls = process_SBP(
    SBP="/path/to/lh.user_phenotype.func.gii",
    parcellation="/path/to/lh.HCPMMP1.fsLR.32k.label.gii",
    atlas="fsLR", density="32k", hemi="L", n_perm=1000, seed=123,
    data_dir="/path/to/neuromaps_cache", n_jobs=-1,
)
phenotype.to_csv("phenotype.csv")
nulls.to_csv("nulls.csv")
```

Use the original `medial_wall_dir` or explicit `medial_wall` for an established
mask. Alternative nulls use `null_method`/`null_kwargs`; prepared regional inputs
use `zoom.generate_nulls` directly. Read the modular-input tutorial for geometry,
orientation and AHBA options. Never pass another phenotype's saved null values.

## Prepare AHBA expression (full-reference or leave-one-donor-out)

Prepare regional AHBA expression and cross-donor differential stability (`DS`)
with `zoom.prepare.abagen_ctx`. For donor-specific HCP-MMP parcellations
downloaded and extracted from Figshare `6852911`, load the donor-ID-to-image
mapping with `zoom.prepare.fetch_atlas("HCP-MMP", image=..., info=...)` and pass
`atlas=hcp["image"]`, `atlas_info=hcp["info"]`, and an AHBA cache `data_dir`:

```python
from zoom.prepare import abagen_ctx, fetch_atlas

hcp = fetch_atlas("HCP-MMP", image=donor_image_dict, info="/path/to/HCPMMP_info.csv")
# Full-reference (all 6 donors): exclude_donors=None
# Leave-one-donor-out: e.g. exclude_donors=["9861"] (repeat for 9861, 10021, 12876, 14380, 15496, 15697)
expression, ds = abagen_ctx(
    atlas=hcp["image"],
    atlas_info=hcp["info"],
    data_dir="/path/to/ahba_cache",
    donors_threshold=3,
    gene_stability_threshold=0.5,
    exclude_donors=None,
    lr_mirror="rightleft",
    hemisphere="L",
)
expression.to_csv("expression.csv")
ds.to_csv("DS.csv")
```

For leave-one-donor-out (LODO) runs, exclude each donor before the full abagen
pipeline (`exclude_donors=[donor_id]`), align `phenotype` and `nulls` to the
retained `expression.index`, and pass that fold's recalculated `ds` to `ZOOM_SC`
(do not reuse a fixed 6-donor `DS.csv`). The paper's Supplementary Fig. 8
robustness benchmark used `components=10`, `gene_size=300`, and `metric="VIP"`
for controlled cross-phenotype comparisons, though users may freely test other
component numbers (including CV selection) or gene-set sizes for sensitivity
analyses.

## Fixed-component CLI route

After preparation, a fixed-component run can use the installed CLI. The following
is specifically the **FG2 tutorial**, with already prepared FG2 inputs:

```bash
python -m zoom run --expression expression.csv --sbp FG2.csv \
  --permutations FG2_nulls.csv --components 14 \
  --adata adata_ctx_gss.h5ad --ds DS.csv --processed \
  --gene-size 35 --direction negative --fdr-method group_bh \
  --group Subcluster --alpha 0.1 --prediction-repeats 101 --cv 10 \
  --save-adata --n-jobs -1 --output-dir results/FG2
```

For a new phenotype, use its filenames and predeclared model/scoring settings.
CLI components are mandatory; automatic selection requires the Python route
below. A short execution check can use fewer nulls/cells and one prediction
repeat, with its outputs clearly distinguished from final inference.

## Python route with optional component selection

Create `analysis.json` in the working directory. Paths are relative to that
directory. This configuration preserves the FG2 tutorial settings:

```json
{
  "expression": "expression.csv", "phenotype": "FG2.csv",
  "nulls": "FG2_nulls.csv", "adata": "adata_ctx_gss.h5ad", "ds": "DS.csv",
  "output": "results/FG2_python", "processed": true,
  "components": 14, "candidate_components": [1, 2, 3, 4, 5],
  "cv": 10, "selection_repeats": 30, "prediction_repeats": 101,
  "seed": 123, "metric": "VIP", "bootstraps": 1000,
  "gene_size": 35, "gene_bins": 20, "directions": ["negative"],
  "fdr_method": "group_bh", "group": "Subcluster", "alpha": 0.1,
  "min_score": 3, "save_adata": true
}
```

For a new phenotype requiring component selection, use `"components": null`
and set a feasible, scientifically justified candidate range. Candidates must
fit within the retained genes and training observations in each CV fold. The
example range above is illustrative and is ignored when components are fixed.
Record the selection design; the existing selection/performance workflow is
not a nested evaluation of every analysis choice. `directions` can contain both
`"positive"` and `"negative"` when both contrasts are planned.

Save and execute this code in that directory with ZOOM installed:

```python
import json
from pathlib import Path

import pandas as pd
import scanpy as sc
from threadpoolctl import threadpool_limits
from zoom import ZOOM_SC
from zoom.nulls import available_cpus

config = json.loads(Path("analysis.json").read_text())
output = Path(config["output"])
output.mkdir(parents=True, exist_ok=False)

def read_matrix(path):
    frame = pd.read_csv(path, converters={0: str}, keep_default_na=False)
    return frame.set_index(frame.columns[0]).replace("", float("nan")).astype(float)

workers = available_cpus(-1)
with threadpool_limits(limits=1):
    model = ZOOM_SC(
        adata=sc.read_h5ad(config["adata"]),
        expression=read_matrix(config["expression"]),
        SBP=read_matrix(config["phenotype"]),
        SBP_perm=read_matrix(config["nulls"]), DS=read_matrix(config["ds"]),
        processed=config["processed"], best_comp=config["components"],
        cv=config["cv"], seed=config["seed"], n_jobs=workers,
    )
    model.cv_PLSR(
        ncomps=config["candidate_components"],
        repeats_cv=config["selection_repeats"],
        repeats_pred=config["prediction_repeats"],
    )
    model.get_gene_contrib(metric=config["metric"], n_boot=config["bootstraps"])
    model.PLS_report.to_csv(output / "gene_contributions.csv")
    model.weight_perm.to_csv(output / "gene_weights_null.csv")
    model.sign_perm.to_csv(output / "gene_signs_null.csv")
    model.PLS_performance["Predictions"].to_csv(output / "predictions.csv")
    scores_by_direction = {}
    for direction in config["directions"]:
        if direction not in {"positive", "negative"}:
            raise ValueError("directions must contain positive or negative")
        model.get_SBP_score(
            direction=(direction == "positive"), gene_size=config["gene_size"],
            n_genebin=config["gene_bins"],
            fdr_method=config["fdr_method"], group=config["group"],
            alpha=config["alpha"], min_score=config["min_score"],
        )
        scores_by_direction[direction] = model.SBP_scores.copy()
        model.SBP_scores.to_csv(output / f"cell_scores_{direction}.csv")
    if config["save_adata"]:
        model.adata.write_h5ad(output / "cached_gss.h5ad")

report = {
    "status": "core_complete", "configuration": config, "workers": workers,
    "selected_components": int(model.best_comp),
    "regions": model.expression.shape[0], "genes": model.expression.shape[1],
    "cells": model.adata.n_obs, "null_maps": model.SBP_perm.shape[1],
    "performance": {"r": float(model.PLS_r), "Q2": float(model.PLS_Q2),
                    "p_perm": float(model.PLS_p_perm)},
    "downstream_status": "not_run",
}
(output / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
```

The h5ad retains GSS and the **last** scored direction. Use the saved direction
tables for earlier results. Run direction-specific downstream analysis directly
after that direction's scoring, or rescore it on the same model first. The saved
h5ad does not serialize fitted PLS or all direction-specific results. A failed
run may leave a partial output directory; inspect it and choose a new directory
for a restart. Reuse completed preparation files and GSS instead of overwriting
earlier results.

The control-matching bins also need enough eligible genes in each surrogate
ranking. Very small gene universes may fail to supply matched controls; check
this before a full run. Adapt and record the gene count/binning for a new
reference rather than replacing unavailable control genes or modifying the
scoring implementation. The FG2 example retains 20 bins.

## Requested downstream stages

* Spatial GSEA: load a fixed GMT with `gseapy.read_gmt` and call
  `model.GSEA(gene_sets=library, min_size=50, max_size=500)`. Keep the chosen gene
  metric explicit. A separate `ZOOM` object is needed when switching to PLS1
  without replacing the VIP contributions used for cell scoring.
* Within-class gene contrasts: `model.downstream_ans(group="Cluster",
  rank_method="logreg", flag_region=False)` uses the current direction's cell
  scores. Check sufficient cells on both sides of the contrast. Scanpy uses
  `adata.raw` when present under the validated API, otherwise X (GSS here).
  Logistic-regression `Deviation` is a ranking coefficient, not an RNA fold change.
* Anatomical enrichment: supply actual region/dataset/donor columns through
  `region_col`, `batch_col`, `dataset` and `indvd_col`, and set `flag_region=True`.
  Do not assume that another reference uses the study's `Area.v2`, `Dataset`,
  `Indvd` or `Siletti2023` names. Inspect resulting DEG/Region Enrichment tables
  and record skipped or untestable groups.
* Plots: use available UMAP coordinates for cell scores, the matched atlas for
  phenotype displays, and labeled numerical tables for summaries. Preserve
  donor-level replication when interpreting uncertainty; cells from one donor
  are not independent biological replicates.

These are conditional extensions; the core example above does not claim to run
them. Export their tables and update the stage record when actually executed.
Paper-specific networks, simulations and experimental panels are separate
workflows documented in the paper directory.
