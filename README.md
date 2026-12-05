# ZOOM (Zoom from Macro to Micro)

## Decoding molecular and cellular underpinnings of macroscopic spatial brain phenotypes with ZOOM
ZOOM is a Python-based integrative framework for linking macroscopic and mesoscopic spatial brain phenotypes (SBPs) with microscopic molecular, cellular information.

[![python >=3.9](https://img.shields.io/badge/python-%3E%3D3.9-brightgreen)](https://www.python.org/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18821772.svg)](https://doi.org/10.5281/zenodo.18821772)

![avatar](docs/demonstration.png)

The study is published in [Nature Methods (2026)](https://doi.org/10.1038/s41592-026-03348-8). Reproduction notebooks for the 5 main, 6 Extended Data and 9 Supplementary figures, with data requirements and validation status, are available in [paper/README.md](paper/README.md). The pseudocode for ZOOM's main framework is available [here](paper/pseudocode.pdf).

## Tutorial
To get started with ZOOM, we recommend creating a dedicated conda environment to manage dependencies:
```
# Create and activate the environment
conda create -n zoom_env python=3.9
conda activate zoom_env

# Clone the repository and install dependencies
git clone https://github.com/SpaTrek/ZOOM.git
cd ZOOM
pip install -r requirements.txt
pip install .
```
This tutorial demonstrates how to use ZOOM to decode the single-cell underpinnings of adolescent myelination changes (ΔMT). Download the [Demonstration Data](https://drive.google.com/file/d/1kQ6hbkaS7PvuaTy3hyCcY3cVNnD_gjvy/view?usp=sharing) and place it in your working directory (e.g., ./ZOOM_demodata).
```python
import scanpy as sc
import pandas as pd
import numpy as np
import zoom
import os
os.chdir("./ZOOM_demodata")

# Prepare AHBA expression and SBP data
expression = pd.read_csv("expression_HCPMMP.csv",index_col=0)
SBP, SBP_perm = zoom.prepare.process_SBP(
    SBP="lh.deltaMT.fsLR.32k.func.gii",
    parcellation="lh.HCPMMP1.fsLR.32k.label.gii",
    atlas="fsLR", density="32k", hemi="L",
    n_perm=1000, seed=123
)

# Keep valid regions
SBP = SBP[SBP.index.isin(expression.index)]
SBP_perm = SBP_perm[SBP_perm.index.isin(expression.index)]
# Prepare ZOOM_SC object for analysis
adata = sc.read_h5ad("adata_ctx.h5ad")
zoom_obj = zoom.ZOOM_SC(
    adata=adata,
    expression=expression,
    SBP=SBP,
    SBP_perm=SBP_perm,
    best_comp=9,  # Fixed model for the ΔMT demonstration.
    processed=True
)
zoom_obj.cv_PLSR()
zoom_obj.get_gene_contrib(metric="VIP")

# Compute ZOOM single-cell score
zoom_obj.get_SBP_score(
    direction=True,
    gene_size=30,
    fdr_method="group_bh",
    alpha=0.1,
    group="Subcluster"
)

# For visualization
zoom_obj.adata.obs["norm_score"] = zoom_obj.SBP_scores["norm_score"]
zoom_obj.adata.obs["p_fdr0.1"] = zoom_obj.SBP_scores["p_fdr0.1"]
# Filter for significant scores
zoom_obj.adata.obs['sig_score'] = zoom_obj.adata.obs['norm_score'].where(
    (zoom_obj.adata.obs['p_fdr0.1'] == 'True') & (zoom_obj.adata.obs['norm_score'] > 3), 
    other=np.nan
)
# Plotting
sc.pl.embedding(zoom_obj.adata, basis='umap', color=['Cluster', 'norm_score', 'sig_score'], 
                size=5, color_map='magma', frameon=False)
```
CPU times: user 6min 48s, sys: 43min 58s, total: 50min 47s, Wall time: 2min 43s

![avatar](docs/demo_results.png)
Detailed guidance of ZOOM can be found [here](https://zoom-tutorial.readthedocs.io/en/latest/).

## ZOOM Agent Skill

Use the [ZOOM Agent Skill](skills/zoom-analysis/SKILL.md) to guide an AI agent
through input inspection, public reference-data acquisition, spatial preparation,
PLS, single-cell scoring and applicable downstream analyses. Keep the complete
`skills/zoom-analysis/` directory when installing it in a compatible agent; other
agents can read its `SKILL.md` and linked references directly. Python execution,
filesystem access and network access for uncached public data are required.

For example, give the agent your phenotype path, space/parcellation, hemisphere,
statistic direction, output directory and resource limits, then ask it to follow
the skill. See [Run ZOOM with an AI agent](https://zoom-tutorial.readthedocs.io/en/latest/agent.html)
for ready-to-copy prompts and supported input routes. NIfTI/CIFTI require an
explicit preparation step; the CLI consumes prepared CSV inputs. A reference
download or spatial mismatch is reported before dependent analysis proceeds.

The [repository guide](AGENTS.md) records analysis conventions and development
checks. The skill includes a standard-library Figshare helper for versioned
file listings, bounded downloads, checksum verification and cache reuse. It
does not upload the user's imaging data or alter the ZOOM statistical methods.

## Modular inputs

Use `zoom.generate_nulls` for spin, BrainSMASH, Eigenstrapping, Moran spectral
randomization, precomputed maps or a custom generator. `zoom.prepare.process_SBP`
exposes these methods through `null_method` while retaining the published spin
default. `abagen_ctx` now exposes donors, mirroring, anatomical filters,
normalization and percentile/absolute stability thresholds. See the
[modular-input guide](docs/user_guide/modular_inputs.rst) and
[executable example](examples/modular_inputs.ipynb).

## Command-line tutorial

Installing this repository with `python -m pip install .` also installs the
`zoom` command. Use `zoom --help`, `zoom run --help` or `python -m zoom --help`
to inspect the interface. The CLI calls the same `ZOOM` and `ZOOM_SC` methods
as the Python tutorial.

Prepare the following CSV files, with a header and row identifiers in the first
column. Regional identifiers are matched by label, so their row order may differ.

| Input | Rows | Data columns |
| --- | --- | --- |
| `expression.csv` | Regions | Genes |
| `FG2.csv` | Regions | One phenotype |
| `FG2_nulls.csv` | Regions | Spatial-null maps, one per column |
| `DS.csv` (single-cell analysis) | Genes | A column named `DS` |

For example, save the Python tutorial's prepared objects using
`expression.to_csv("expression.csv")`, `SBP.to_csv("FG2.csv")` and
`SBP_perm.to_csv("FG2_nulls.csv")` **after preparing FG2 as the phenotype**.
Use `hcp_ds.to_csv("DS.csv")` for differential stability returned by
`zoom.abagen_ctx`. Null maps may come from any supported spatial method or an
external generator; generate them with geometry appropriate to the phenotype
before using the CLI. The filenames below are illustrative and do not identify
additional bundled data. See the [modular-input guide](docs/user_guide/modular_inputs.rst)
for preparing alternative AHBA inputs and null models.

Run gene-level analysis with the fixed **14-component FG2 model**:

```bash
zoom run --expression expression.csv --sbp FG2.csv \
  --permutations FG2_nulls.csv --components 14 \
  --n-jobs -1 --output-dir results/FG2_genes
```

This produces `gene_contributions.csv`, `gene_weights_null.csv`,
`gene_signs_null.csv` and `run.json` (parameters, input paths, versions and
retained dimensions). VIP is the default contribution metric; `--metric RC`
and `--metric PLS1 --bootstraps 1000` are also available. Components are always
specified explicitly; the CLI does not repeat component selection. Add
`--prediction-repeats 101 --cv 10` to evaluate cross-validated performance and
its spatial permutation test, with predictions and summary statistics saved.
This additional evaluation is skipped by default; gene-level permutation
testing still uses every supplied null map.

To include single-cell scoring, supply an h5ad and differential stability:

```bash
zoom run --expression expression.csv --sbp FG2.csv \
  --permutations FG2_nulls.csv --components 14 \
  --adata adult_ctx_gss.h5ad --ds DS.csv \
  --gene-size 30 --direction positive --fdr-method group_bh \
  --group Subcluster --save-adata --n-jobs -1 \
  --output-dir results/FG2_cells_30
```

The single-cell run retains genes shared with the h5ad before fitting PLS,
matching `ZOOM_SC`. `--group` must name the actual cell-annotation column.
The gene count is configurable; use the count specified for your analysis
(the archived paper FG2 run uses 30). Additional outputs are `cell_scores.csv`
and, with `--save-adata`, `scored.h5ad`. Existing `layers['gss']` is reused.
If absent, GSS is calculated after raw QC (250 genes per cell and 50 cells per
gene by default); `--processed` skips QC for data already prepared for analysis.
`--min-genes`, `--min-cells` and `--neighbors` configure this preparation.

To try another gene count, use the saved h5ad. It contains both GSS and DS,
so no separate `--ds` is required:

```bash
zoom run --expression expression.csv --sbp FG2.csv \
  --permutations FG2_nulls.csv --components 14 \
  --adata results/FG2_cells_30/scored.h5ad \
  --gene-size 35 --direction positive --fdr-method group_bh \
  --group Subcluster --n-jobs -1 --output-dir results/FG2_cells_35
```

This reuses GSS and refits PLS on the retained genes. Input files are read without
being overwritten, and the output directory must be new or empty. `--n-jobs -1`
uses the available CPU allocation, including Slurm limits, with one BLAS thread
per worker. A small null set and `--prediction-repeats 1` can check execution;
use the planned number of null maps and prediction repeats for inference.
For figure reproduction and the documented provenance limitations, see
[paper/README.md](paper/README.md) and [paper/PROVENANCE.md](paper/PROVENANCE.md).

## Citation

If you use ZOOM in your research, please cite the published article:

Nie, S., An, D., Zhao, Q. et al. Decoding molecular and cellular underpinnings of
macroscopic spatial brain phenotypes with ZOOM. *Nature Methods* (2026).
[https://doi.org/10.1038/s41592-026-03348-8](https://doi.org/10.1038/s41592-026-03348-8).
Published online 4 December 2026.

```bibtex
@article{Nie2026ZOOM,
  author  = {Nie, Shuyang and An, Dadao and Zhao, Qikun and Zhou, Zhuchen
             and Zhang, Ziyi and Zhu, Jinjin and Liu, Mengting and Zhang, Shuo
             and Wang, Yifei and Chen, Zhong and Liao, Jie and Zheng, Yanrong},
  title   = {Decoding molecular and cellular underpinnings of macroscopic spatial brain phenotypes with {ZOOM}},
  journal = {Nature Methods},
  year    = {2026},
  month   = dec,
  doi     = {10.1038/s41592-026-03348-8},
  url     = {https://doi.org/10.1038/s41592-026-03348-8}
}
```
