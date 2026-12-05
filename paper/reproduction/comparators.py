"""Python scoring methods used in the receptor and simulation benchmarks."""
import numpy as np
import pandas as pd
from scipy import sparse
from .analysis import gene_report, PARAMETERS
from .scdrs_parallel import score_cell_parallel


def covariates(adata):
    frame = adata.obs[["Area.v2", "Dataset", "nFeature_RNA"]].copy()
    for column in ["Area.v2", "Dataset"]:
        frame[column] = pd.factorize(frame[column])[0]
    frame["const"] = 1
    return frame.astype(np.float32).fillna(frame.mean())


def run(paths, mode="receptors", methods=("Seurat", "VISION", "scDRS")):
    import scanpy as sc
    import scdrs

    if mode == "receptors":
        phenotypes = ["MU", "KAPPA", "HTR1A", "HTR4", "GABRA5", "CNR1"]
        sizes, folder = PARAMETERS["gene_sizes"], "HCPMMP"
    elif mode == "simulations":
        from .benchmarks import GROUND_TRUTH

        phenotypes = list(GROUND_TRUTH)
        sizes, folder = [30], "HCPMMP/CellTypeMixed"
    else:
        raise ValueError("mode must be receptors or simulations.")
    for method in methods:
        adata = sc.read_h5ad(paths.input("dataset_reannot/adult_ctx_gss.h5ad"))
        adata.layers.clear()
        cov = covariates(adata)
        if method == "scDRS":
            scdrs.preprocess(adata, cov=cov)
        else:
            means = np.asarray(adata.X.mean(axis=0)).ravel()
            matrix = adata.X.toarray() if sparse.issparse(adata.X) else adata.X.copy()
            adata.X = scdrs.pp.reg_out(matrix - means, cov.to_numpy()) + means
        for size in sizes:
            scores = pd.DataFrame(index=adata.obs_names)
            for phenotype in phenotypes:
                count = 50 if mode == "simulations" and "_" in phenotype else size
                report = gene_report(paths, phenotype, folder)
                ranked = report.sort_values(
                    ["p_perm", "Weight"], ascending=[True, False]
                )
                ranked = ranked.loc[ranked.Sign > 0].head(count)
                if method == "Seurat":
                    result = scdrs.method.score_cell_scanpy(adata, list(ranked.index))[
                        "score_z"
                    ]
                elif method == "VISION":
                    result = scdrs.method.score_cell_vision(adata, list(ranked.index))[
                        "norm_score"
                    ]
                elif method == "scDRS":
                    result = score_cell_parallel(
                        adata,
                        list(ranked.index),
                        ranked.Weight.to_numpy(),
                        n_genebin=50,
                        n_jobs=paths.n_jobs,
                    )["norm_score"]
                else:
                    raise ValueError(f"Unknown Python scoring method: {method}.")
                scores[phenotype] = result
            target = (
                f"Revision/Receptor_Benchmark/{method}_{size}genes.csv"
                if mode == "receptors"
                else f"Revision/SBP_simulation/CellTypeMixed_{method}.csv"
            )
            scores.to_csv(paths.result(target))
        del adata
