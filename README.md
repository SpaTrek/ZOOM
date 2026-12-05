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
This tutorial demonstrates how to use ZOOM to decode the single-cell underpinnings of adolescent myelination changes (ΔMT). you need to download the [Demonstration Data](https://drive.google.com/file/d/1kQ6hbkaS7PvuaTy3hyCcY3cVNnD_gjvy/view?usp=sharing) and place it in your working directory (e.g., ./ZOOM_demodata).
```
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
    best_comp=9, #This can be tested via zoom, but takes time
    processed = True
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

## Citation
Nie, S. et al. Decoding molecular and cellular underpinnings of macroscopic spatial brain phenotypes with ZOOM. *Nature Methods* (2026). https://doi.org/10.1038/s41592-026-03348-8

### Modular inputs

Use `zoom.generate_nulls` for spin, BrainSMASH, Eigenstrapping, Moran spectral
randomization, precomputed maps or a custom generator. `zoom.prepare.process_SBP`
exposes these methods through `null_method` while retaining the published spin
default. `abagen_ctx` now exposes donors, mirroring, anatomical filters,
normalization and percentile/absolute stability thresholds. See the
[modular-input guide](docs/user_guide/modular_inputs.rst) and
[executable example](examples/modular_inputs.ipynb).
