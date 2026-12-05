"""Spatial-null models and cell-level probability calibration."""
import numpy as np
import pandas as pd
from . import data
from .analysis import PARAMETERS

NULL_MODELS = ["Spin", "BrainSMASH", "Eigenstrapping", "MSR", "Shuffle"]
METHODS = ["Seurat", "VISION", "VAM", "UCell", "scDRS"] + [
    "ZOOM-" + name for name in NULL_MODELS + ["RandomGene"]
]


def fit_null(paths, number, method="Spin", n_permutations=1000, *, null_kwargs=None):
    """Regenerate one calibration fit using the public spatial-null interface.

    Model-specific overrides are explicit sensitivity settings. Use the archived
    probability matrices for exact reconstruction of the published benchmark.
    """
    from zoom import ZOOM
    from zoom.data_loader import load_parc
    import nibabel as nib
    from .spatial_nulls import process_SBP

    expression = data.csv(paths, "HCPMMP/expression_HCPMMP.csv")
    filename = paths.input(
        f"Revision/SPT/Null_simulation/Null_SBP/null_{number}.func.gii"
    )
    atlas = paths.input("HCPMMP/lh.HCPMMP1.fsLR.32k.label.gii")
    if method not in NULL_MODELS:
        raise ValueError(f"Unknown null model: {method}.")
    options = {}
    overrides = dict(null_kwargs or {})
    surface = "Revision/SPT/surface/fsLR_32k/space-fsLR_den-32k_hemi-lh_"
    if method == "BrainSMASH":
        options.update(
            D=paths.input(surface + "D_sorted.npy"),
            index=paths.input(surface + "index.npy"),
        )
    if method == "Eigenstrapping":
        options.update(
            emodes=paths.input(surface + "emodes.txt"),
            evals=paths.input(surface + "evals.txt"),
            num_modes=600,
            resample=True,
            use_cholmod=False,
        )
    if method == "MSR" and "w" not in overrides:
        from brainspace.mesh.mesh_io import read_surface
        from brainspace.mesh import mesh_elements
        from neuromaps.datasets import fetch_fslr
        from zoom.prepare import fetch_medial_wall

        mesh = read_surface(str(fetch_fslr(density="32k")["midthickness"][0]))
        mask = np.ones(mesh.n_points, dtype=bool)
        mask[fetch_medial_wall("fsLR", "32k", "L")] = False
        weights = mesh_elements.get_ring_distance(mesh, n_ring=1, mask=mask)
        weights.data = 1.0 / weights.data
        weights.eliminate_zeros()
        options["w"] = weights
    options.update(overrides)
    if method == "Shuffle":
        labels = load_parc(atlas, "fsLR", "32k", "lh")
        values = np.asarray(nib.load(filename).agg_data())
        parcels = sorted(set(labels.astype(int)) - {0})
        observed = pd.DataFrame(
            {"SBP": [values[labels == p].mean() for p in parcels]}, index=parcels
        )
        rng = np.random.default_rng(123 * number)
        nulls = pd.DataFrame(
            np.column_stack(
                [rng.permutation(observed.SBP) for _ in range(n_permutations)]
            ),
            index=observed.index,
        )
    else:
        observed, nulls = process_SBP(
            filename,
            atlas,
            "fsLR",
            "32k",
            "lh",
            n_permutations,
            seed=123 * number,
            null_method=method,
            null_kwargs=options,
            n_jobs=paths.n_jobs,
        )
    model = ZOOM(
        expression,
        data.align(observed, expression.index),
        data.align(nulls, expression.index),
        best_comp=5,
        seed=123,
        n_jobs=paths.n_jobs,
    )
    model.get_gene_contrib()
    prefix = f"Revision/SPT/Null_simulation/{method}/null_{number}"
    for field, suffix in [
        ("PLS_report", "PLS_report"),
        ("weight_perm", "weight_perm"),
        ("sign_perm", "sign_perm"),
    ]:
        getattr(model, field).to_csv(paths.result(prefix + "_" + suffix + ".csv"))
    return model


def sampled_reference(paths):
    import scanpy as sc

    reference = sc.read_h5ad(paths.input("dataset_reannot/adult_ctx_gss.h5ad"))
    # RandomState preserves the original np.random.seed(123); np.random.choice sequence.
    indices = np.random.RandomState(123).choice(reference.n_obs, 100000, replace=False)
    sample = reference[indices].copy()
    del reference
    pd.DataFrame(index=sample.obs_names).to_csv(
        paths.result("dataset_reannot/benchmarking_100000cells.csv")
    )
    return sample


def zoom_probabilities(paths, adata, size, method="Spin", null_numbers=range(1, 101)):
    from zoom.sc_tool import score_cell_zoom
    from .random_gene import score_cell_zoom_random_gene

    ds = data.csv(paths, "HCPMMP/DS_HCPMMP.csv").reindex(adata.var_names)
    adata.uns["GENE_STATS"] = ds.copy()
    maxima = adata.layers["gss"].max(axis=0)
    ds["gss_max"] = np.asarray(
        maxima.toarray() if hasattr(maxima, "toarray") else maxima
    ).ravel()
    adata.uns["GENE_STATS"] = ds
    adata.X = adata.layers["gss"]
    result = pd.DataFrame(index=adata.obs_names)
    for number in null_numbers:
        base_method = "Shuffle" if method == "RandomGene" else method
        prefix = f"Revision/SPT/Null_simulation/{base_method}/null_{number}"
        report, weights, signs = [
            data.csv(paths, prefix + "_" + suffix + ".csv")
            for suffix in ["PLS_report", "weight_perm", "sign_perm"]
        ]
        args = (
            adata,
            report,
            "Weight",
            "Sign",
            "p_perm",
            weights,
            signs,
            True,
            size,
            "gss_max",
            "DS",
            20,
            False,
            False,
            paths.n_jobs,
        )
        scores = (
            score_cell_zoom_random_gene(*args, seed=123456)
            if method == "RandomGene"
            else score_cell_zoom(*args)
        )
        result[f"pval_{number}"] = scores.pval
    _write_probabilities(paths, result, f"ZOOM-{method}", size)
    return result


def summarize(paths, size, methods=METHODS):
    from .benchmarks import summarize_null_runs

    parts = []
    for method in methods:
        values = data.csv(
            paths, f"Revision/SPT/P-values/Permu_model/{method}_pvals_{size}genes.csv"
        )
        if values.shape != (100000, 100):
            raise ValueError(
                f"{method}: expected 100,000 cells and 100 null simulations."
            )
        # The original figures use a common probability floor of 1 / 100,000.
        summary = summarize_null_runs(values.clip(lower=1e-5))
        summary.index.name = "Quantile"
        summary = summary.reset_index().assign(Method=method)
        summary.index = [f"{method}_{q:.1f}" for q in summary.Quantile]
        parts.append(summary)
    result = pd.concat(parts)
    result.to_csv(
        paths.result(f"source_data/Fig2/Benchmark_null_simulation_{size}genes.csv")
    )
    return result


def comparator_probabilities(
    paths, size, methods=("Seurat", "VISION", "scDRS"), null_numbers=range(1, 101)
):
    """Recalculate comparator probabilities using the original sampled cells."""
    import scdrs
    from scipy import sparse
    from .comparators import covariates
    from .scdrs_parallel import score_cell_parallel

    outputs = {}
    for method in methods:
        adata = sampled_reference(paths)
        cov = covariates(adata)
        adata.layers.clear()
        if method == "scDRS":
            scdrs.preprocess(adata, cov=cov)
        else:
            means = np.asarray(adata.X.mean(axis=0)).ravel()
            matrix = adata.X.toarray() if sparse.issparse(adata.X) else adata.X.copy()
            adata.X = scdrs.pp.reg_out(matrix - means, cov.to_numpy()) + means
        output = pd.DataFrame(index=adata.obs_names)
        for number in null_numbers:
            report = data.csv(
                paths, f"Revision/SPT/Null_simulation/Spin/null_{number}_PLS_report.csv"
            )
            report = report.sort_values(["p_perm", "Weight"], ascending=[True, False])
            genes = report.loc[report.Sign > 0].head(size)
            if method == "Seurat":
                result = scdrs.method.score_cell_scanpy(adata, list(genes.index))[
                    "pval"
                ]
            elif method == "VISION":
                result = scdrs.method.score_cell_vision(adata, list(genes.index))[
                    "norm_pval"
                ]
            elif method == "scDRS":
                result = score_cell_parallel(
                    adata,
                    list(genes.index),
                    genes.Weight.to_numpy(),
                    n_genebin=50,
                    n_jobs=paths.n_jobs,
                )["pval"]
            else:
                raise ValueError(f"Unknown method: {method}.")
            output[f"pval_{number}"] = result
        _write_probabilities(paths, output, method, size)
        outputs[method] = output
        del adata
    return outputs


def _write_probabilities(paths, frame, method, size):
    """Keep bounded diagnostic runs separate from the complete calibration matrix."""
    prefix = "Revision/SPT/P-values/Permu_model"
    if set(frame.columns) == {f"pval_{number}" for number in range(1, 101)}:
        frame.to_csv(paths.result(f"{prefix}/{method}_pvals_{size}genes.csv"))
    else:
        for column in frame:
            frame[[column]].to_csv(
                paths.result(f"{prefix}/partial/{method}_{size}genes/{column}.csv")
            )
