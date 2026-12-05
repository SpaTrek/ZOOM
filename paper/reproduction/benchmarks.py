"""Recompute benchmark summaries from the cell-level method outputs."""
import numpy as np
import pandas as pd
from scipy import stats

from . import data
from .analysis import PARAMETERS
from .benchmark_metrics import evaluate_score_dataframe, evaluate_bulk_score_dataframe

GROUND_TRUTH = {
    "L23IT": "L2/3 IT",
    "L6CT": "L6 CT & L6b",
    "SST": "SST",
    "Astro": "Astrocyte",
    "Micro": "Microglia",
    "L23IT_Astro": ["L2/3 IT", "Astrocyte"],
    "Oligo_VLMC": ["Oligodendrocyte", "Vascular"],
}
TASK_LABELS = [
    "L2/3 IT",
    "L6 CT & L6b",
    "SST",
    "Astro",
    "Micro",
    "L2/3 IT + Astro",
    "Oligo + VLMC",
]
METHODS = ["Seurat", "VISION", "VAM", "UCell", "scDRS", "ZOOM"]
RECEPTORS = dict(
    zip(
        ["MU", "KAPPA", "HTR1A", "HTR4", "GABRA5", "CNR1"],
        ["OPRM1", "OPRK1", "HTR1A", "HTR4", "GABRA5", "CNR1"],
    )
)


def cell_type_labels(paths):
    return data.cells(paths).Cluster.replace(
        {"L6 CT": "L6 CT & L6b", "L6b": "L6 CT & L6b"}
    )


def simulation_summary(paths):
    labels = cell_type_labels(paths)
    single, bulk = {}, {}
    for method in METHODS:
        suffix = "" if method == "ZOOM" else "_" + method
        scores = data.align(
            data.csv(paths, f"Revision/SBP_simulation/CellTypeMixed{suffix}.csv"),
            labels.index,
        )
        result = evaluate_score_dataframe(
            scores,
            GROUND_TRUTH,
            labels,
            summary_stat="median",
            target_strategy="combined",
            min_cells_per_celltype=20,
        )
        single[method] = result.set_index("task").loc[
            list(GROUND_TRUTH), "standardized_top2_margin"
        ]
        if method == "ZOOM":
            summary = scores.groupby(labels, observed=True).median()
            result = evaluate_bulk_score_dataframe(
                summary, GROUND_TRUTH, target_summary="mean"
            )
            bulk[method] = result.set_index("task").loc[
                list(GROUND_TRUTH), "standardized_margin"
            ]
    for method in ["Bulk", "GSEA"]:
        scores = data.csv(paths, f"Revision/SBP_simulation/CellTypeMixed_{method}.csv")
        result = evaluate_bulk_score_dataframe(
            scores, GROUND_TRUTH, target_summary="mean"
        )
        bulk[method] = result.set_index("task").loc[
            list(GROUND_TRUTH), "standardized_margin"
        ]
    single, bulk = pd.DataFrame(single), pd.DataFrame(bulk)[["Bulk", "GSEA", "ZOOM"]]
    single.index = bulk.index = TASK_LABELS
    bulk = bulk.rename(columns={"Bulk": "Bulk-deconvolution"})
    for name, frame in [("sc", single), ("bulk", bulk)]:
        frame.to_csv(paths.result(f"source_data/Fig2/Benchmark_{name}_methods.csv"))
    return single, bulk


def mean_ci(values, confidence=0.95):
    """Student's t interval across simulation or gene-size runs."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("A confidence interval requires at least two valid values.")
    mean = values.mean()
    half = stats.t.ppf((1 + confidence) / 2, len(values) - 1) * stats.sem(values)
    return mean, mean - half, mean + half


def receptor_summary(paths):
    """Use raw RNA for comparator methods and GSS for ZOOM, as in the study."""
    metadata = data.cells(paths)
    from .prepare import receptor_expression

    expression = data.align(receptor_expression(paths), metadata.index)
    groups = {
        "All": np.ones(len(metadata), dtype=bool),
        **{
            name: (metadata.Supercluster == name).to_numpy()
            for name in ["EX-IT", "EX-NIT", "INH-CGE", "INH-MGE", "NN"]
        },
    }
    values = {group: {} for group in groups}
    details = []
    for method in METHODS:
        for size in PARAMETERS["gene_sizes"]:
            scores = data.align(
                data.csv(
                    paths, f"Revision/Receptor_Benchmark/{method}_{size}genes.csv"
                ),
                metadata.index,
            )
            for phenotype, gene in RECEPTORS.items():
                column = gene + ("_gss" if method == "ZOOM" else "_X")
                for group, mask in groups.items():
                    correlation = stats.pearsonr(
                        scores.loc[mask, phenotype], expression.loc[mask, column]
                    ).statistic
                    key = method + "_" + gene
                    values[group].setdefault(key, []).append(correlation)
                    details.append(
                        {
                            "Group": group,
                            "Method": method,
                            "Gene": gene,
                            "Gene size": size,
                            "r": correlation,
                        }
                    )
    summaries = {}
    for group, correlations in values.items():
        frame = pd.DataFrame(
            {key: mean_ci(value) for key, value in correlations.items()},
            index=["Mean", "Lower", "Upper"],
        ).T
        suffix = {
            "All": "",
            "EX-IT": "_IT",
            "EX-NIT": "_NIT",
            "INH-CGE": "_CGE",
            "INH-MGE": "_MGE",
            "NN": "_NN",
        }[group]
        frame.to_csv(paths.result(f"source_data/Suppl/Receptor_corr{suffix}.csv"))
        summaries[group] = frame
    pd.DataFrame(details).to_csv(
        paths.result("derived_benchmarks/receptor_correlations.csv"), index=False
    )
    return summaries


def receptor_scores(paths, recompute_stage1=False):
    """Regenerate the archived ZOOM benchmark while reusing GSS across gene-set sizes."""
    import scanpy as sc
    from .analysis import fit_stage1, load_stage1, single_cell_model

    reference = sc.read_h5ad(paths.input("dataset_reannot/adult_ctx_gss.h5ad"))
    outputs = {
        size: pd.DataFrame(index=reference.obs_names)
        for size in PARAMETERS["gene_sizes"]
    }
    for phenotype in RECEPTORS:
        components = PARAMETERS["archived_receptor_components"][phenotype]
        stage1 = (
            fit_stage1(paths, phenotype, components=components)
            if recompute_stage1
            else load_stage1(paths, phenotype, components=components)
        )
        model = single_cell_model(paths, stage1, reference)
        for size, output in outputs.items():
            model.get_SBP_score(
                direction=True,
                gene_size=size,
                fdr_method="group_bh",
                alpha=0.1,
                group="Subcluster",
                min_score=3,
            )
            output[phenotype] = model.SBP_scores.norm_score.reindex(output.index)
    selected = pd.DataFrame(index=reference.obs_names)
    for size, output in outputs.items():
        output.to_csv(paths.result(f"Revision/Receptor_Benchmark/ZOOM_{size}genes.csv"))
    for phenotype in RECEPTORS:
        selected[phenotype] = outputs[PARAMETERS["table3"][phenotype]["genes"]][
            phenotype
        ]
    selected.to_csv(paths.result("source_data/Suppl/receptor_ZOOM.csv"))
    return outputs


def null_quantiles(pvalues):
    """Return the published theoretical quantiles on the -log10(p) scale."""
    exponents = np.round(np.arange(0.1, 3.01, 0.1), 1)
    if (pvalues.to_numpy() < 0).any() or (pvalues.to_numpy() > 1).any():
        raise ValueError("Expected unadjusted probabilities in [0, 1].")
    quantiles = pvalues.quantile(10.0**-exponents)
    # A zero empirical probability remains infinite; no undocumented pseudocount is added.
    with np.errstate(divide="ignore"):
        transformed = -np.log10(quantiles)
    transformed.index = exponents
    return transformed


def summarize_null_runs(pvalue_runs):
    """Aggregate 100 null simulations with a 95% t interval at each quantile."""
    quantiles = null_quantiles(pvalue_runs)
    if not np.isfinite(quantiles.to_numpy()).all():
        raise ValueError(
            "Zero probabilities require the original method-specific probability floor."
        )
    rows = [mean_ci(row) for row in quantiles.to_numpy()]
    return pd.DataFrame(
        rows, index=quantiles.index, columns=["mean", "ci_lower", "ci_upper"]
    )
