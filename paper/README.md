# Published-figure reproduction

Code for Nie et al., *Decoding molecular and cellular underpinnings of macroscopic spatial brain phenotypes with ZOOM*, **Nature Methods** (2026). [Article](https://doi.org/10.1038/s41592-026-03348-8).

The `figures/` directory contains one independent notebook for each of the 5 main figures, 6 Extended Data figures and 9 Supplementary figures. The notebooks produce individual panels as PDF and PNG files. Final Illustrator page composition is separate from numerical reproduction. `analyses/` contains the underlying analysis entry points; expensive stages are explicitly disabled by default when archived results are available.

**Release status:** all 75 non-experimental plotting entry points run with the author's archived data and generated network inputs. Numerical checks and their scope are listed in [VALIDATION.md](VALIDATION.md). Full reproduction from public downloads is not yet certified: archive completeness and the differences in [PROVENANCE.md](PROVENANCE.md) remain unresolved. In particular, correctly aligned pathway scoring differs from the historical scores because the old R script assigned gene names in a different order. Rendering archived scores does not validate that calculation.

## Install

Run from the repository root:

```bash
conda env create -f paper/environment.yml
conda activate zoom-paper
python -m pip install -r paper/requirements.txt
python -m pip install --no-deps -e .
python -m ipykernel install --user --name zoom-paper --display-name 'Python (zoom-paper)'
```

`requirements.txt` records the Python versions used for server checks, including the exact abagen revision. To regenerate all four spatial-null models, also install `paper/requirements-spatial.txt`.

The network and scoring scripts were exercised with R 4.2.1, Seurat 5.1.0, hdWGCNA 0.4.5, WGCNA 1.73, UCell 2.2.0, VAM 1.1.0 and Matrix 1.6-5. The author's cluster supplies this R through `module load R/4.2.1`; use an equivalent installation elsewhere. The comparator scripts also require `progress`. Each R script writes its `sessionInfo()`. These are tested versions, not a verified clean-install lockfile. The optional experimental scripts additionally require afex and emmeans.

## Configure the data

Extract the study data with the original `AHBA_sc` directory structure. The article identifies [Figshare 34697061](https://doi.org/10.6084/m9.figshare.34697061) as the archive; public access and completeness must still be confirmed. [data_manifest.json](data_manifest.json) specifies required paths, including generated inputs. It is a file contract, not a claim that every file has been verified in the public archive.

```bash
export ZOOM_DATA_ROOT=/path/to/AHBA_sc
export ZOOM_SOURCE_DATA=/path/to/published_source_data
export ZOOM_OUTPUT_ROOT=/path/to/zoom_results
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

`ZOOM_N_JOBS` defaults to the process CPU allocation and respects `SLURM_CPUS_PER_TASK`. Set it only when a smaller worker count is desired. Parallel stages use that allocation; serial statistical routines retain their original algorithms.

Downloaded data are never overwritten. Outputs go to `ZOOM_OUTPUT_ROOT/derived`, and later stages prefer these generated files over archived inputs. Use a fresh output directory when comparing parameter settings. `figures/` contains plots, `tables/` contains numerical summaries, and JSON reports record validation results.

## Replot the published Source Data

This route needs only the publisher's public XLSX files. It does not rerun the underlying single-cell analyses.

```bash
python paper/run.py download-sources
python paper/run.py figures --source-only --keep-going
# Computational figures only:
python paper/run.py figures --exclude-experiments --keep-going
```

The downloader records SHA-256 checksums and retrieves the statistical workbooks from the article's supplementary-material links. Forty-six panel entry points can be plotted this way. The publisher's Supplementary Source Data ZIP contains workbooks for Supplementary Figs. 1–7 and 9; Supplementary Fig. 8 requires the validation-run data.

## Reproduce a complete computational figure

```bash
python paper/run.py preflight
python paper/run.py list
python paper/run.py figures --figure fig2
python paper/run.py figures --figure ed5 --panels c d
```

Alternatively, open a notebook in `figures/`, select the `Python (zoom-paper)` kernel and run all cells from a fresh kernel. Every notebook resolves its own imports and configuration. A missing input produces an explicit error; `--keep-going` records that error and continues with other panels.

Run `analyses/00_prepare.ipynb` to prepare cell metadata, corrected receptor-expression exports, the surface mesh and animal measurement tables. It reuses an existing `gss` layer. If that layer is absent, GSS is calculated once; changing the downstream gene-set size does not recalculate it.

| Figures | Main inputs or generating stage |
| --- | --- |
| Fig. 1 | Original framework illustration |
| Fig. 2; Extended Data 1–3; Supplementary 1–3 | Atlas metadata, simulated phenotypes, method scores, null probabilities; analyses 02–04 |
| Fig. 3; Extended Data 4 | Multimodal cell scores, regional summaries and GSS-based UCell scores; analysis 05 |
| Fig. 4; Extended Data 5 | FG2/SVG scores, logistic-regression rankings and GO 2025 gene sets; analyses 01 and 06 |
| Fig. 5; Extended Data 6 | Individual-animal/cell measurements and original image/trace assets; analysis 10 |
| Supplementary 4–5 | Receptor PET maps, RNA, actual GSS and ten gene-size scoring runs; analysis 04 |
| Supplementary 6–7 | Archived Seurat objects, TOM, module annotations, eigengenes and preservation results; analysis 07 |
| Supplementary 8 | Archived sensitivity runs; analysis 08 |
| Supplementary 9 | Archived cross-validated gene-size curves; analysis 09 |

To calculate pathway scores with correct gene identifiers, first call `reproduction.prepare.export_gss_for_r(paths)` and then run `Rscript paper/R/pathway_scores.R`. The complete matrix is exported with explicit gene/cell identifiers because UCell ranks depend on the full gene universe. This produces a corrected analysis, not an exact reconstruction of the historical pathway table; see [PROVENANCE.md](PROVENANCE.md#pathway-score-gene-identifiers). Use a separate output directory when comparing it with the archived figures. For network plots, run `Rscript paper/R/export_network.R`; full network fitting and preservation are separate scripts.

## Original illustrative and experimental assets

Figure 1, schematic panels, representative microscopy and electrophysiology traces are original assets. They cannot be reconstructed from group means. Put these files under `AHBA_sc/figure_assets/` and supply `assets.json` using [assets.example.json](assets.example.json).

The authors can extract these panels without resampling from their final PDF files:

```bash
python paper/scripts/extract_author_assets.py \
  --source-root /path/to/final_figure_folder \
  --output /path/to/AHBA_sc/figure_assets
```

The extraction script records source checksums and crop coordinates. It retains existing graphical content; it does not regenerate recordings or microscopy measurements. The mouse portion of Extended Data Fig. 6a additionally requires `mouse_nr4a2.csv` with cell identifiers and columns `UMAP1`, `UMAP2`, `Supertype`, and `Nr4a2`. An explicitly labeled original-panel fallback is available when that export is absent.

## Validation and computational cost

```bash
python -m unittest discover -s paper/tests -v
python paper/checks.py
```

The second command compares reconstructed statistics with the published workbooks using a maximum absolute tolerance of `1e-6`. It does not declare a plot numerically reproduced merely because rendering succeeded. See [VALIDATION.md](VALIDATION.md) for completed checks and exclusions.

Full null calibration, repeated PLS fitting and consensus networks can exceed one hour. Run these as separate scheduler jobs; cached inputs support the plotting workflow. During the release audit, computational checks used the allocated 46 CPUs and a 55-minute timeout per job. No complete 100-null-by-1,000-permutation benchmark or de novo atlas integration was rerun.

The previous manuscript notebooks remain available in Git history. Source notebook hashes and extraction locations are recorded in [source_provenance.json](source_provenance.json). Third-party adaptations retain their upstream licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).

## Alternative preparation workflows

The public package now provides the four spatial-null adapters used in revision,
precomputed/custom surrogate inputs, and configurable AHBA processing. See the
[modular-input guide](../docs/user_guide/modular_inputs.rst) and
[bounded executable example](../examples/modular_inputs.ipynb). The paper helper
imports the public implementation instead of maintaining a second copy. Changing
a null model or preprocessing setting is a sensitivity analysis; use the archived
final settings for exact figure reconstruction.
