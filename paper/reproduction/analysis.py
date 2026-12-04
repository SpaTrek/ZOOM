"""Explicit Stage I, single-cell, and gene-prioritization analyses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

PARAMETERS = json.loads(
    (Path(__file__).resolve().parents[1] / "parameters.json").read_text()
)


def inputs(paths, phenotype, folder="HCPMMP"):
    expression = data.csv(paths, "HCPMMP/expression_HCPMMP.csv")
    observed = data.csv(paths, f"{folder}/{phenotype}/{phenotype}_HCPMMP.csv")
    nulls = data.csv(paths, f"{folder}/{phenotype}/{phenotype}_spin_HCPMMP.csv")
    observed = data.align(observed, expression.index)
    nulls = data.align(nulls, expression.index)
    return expression, observed, nulls


def fit_stage1(
    paths,
    phenotype,
    components=None,
    folder="HCPMMP",
    prediction_repeats=101,
    n_permutations=None,
):
    """Fit the specified model; retain ZOOM's published permutation scoring rule."""
    from zoom import ZOOM

    expression, observed, nulls = inputs(paths, phenotype, folder)
    if n_permutations is not None:
        nulls = nulls.iloc[:, :n_permutations]
    if components is None and phenotype in PARAMETERS["table3"]:
        components = PARAMETERS["table3"][phenotype]["components"]
    model = ZOOM(
        expression,
        observed,
        nulls,
        best_comp=components,
        cv=10,
        seed=123,
        n_jobs=paths.n_jobs,
    )
    model.cv_PLSR(repeats_pred=prediction_repeats)
    model.get_gene_contrib(metric="VIP")
    output = f"{folder}/{phenotype}"
    model.PLS_report.to_csv(paths.result(f"{output}/PLS_report.csv"))
    model.weight_perm.to_csv(paths.result(f"{output}/weight_perm.csv"))
    model.sign_perm.to_csv(paths.result(f"{output}/sign_perm.csv"))
    pd.DataFrame(
        [
            {
                "components": model.best_comp,
                "r": model.PLS_r,
                "Q2": model.PLS_Q2,
                "p_perm": model.PLS_p_perm,
                "prediction_repeats": prediction_repeats,
                "permutations": nulls.shape[1],
            }
        ]
    ).to_csv(paths.result(f"{output}/model_summary.csv"), index=False)
    return model


def gene_report(paths, phenotype, folder="HCPMMP"):
    prefix = f"{folder}/{phenotype}"
    for filename in ["PLS_report.csv", f"PLS_report_{phenotype}.csv"]:
        try:
            return data.csv(paths, f"{prefix}/{filename}")
        except FileNotFoundError:
            pass
    legacy = data.csv(paths, f"{prefix}/gene_rep_{phenotype}.csv")
    coefficient = "BETA" if "BETA" in legacy else "RC"
    return pd.DataFrame(
        {
            "p_perm": legacy.p_perm_vip,
            "Weight": legacy.VIP.abs(),
            "Sign": np.where(legacy[coefficient] > 0, 1, -1),
        }
    )


def load_stage1(paths, phenotype, folder="HCPMMP", components=None):
    """Load archived weights, preserving their original signs and row order."""
    from zoom import ZOOM

    expression, observed, nulls = inputs(paths, phenotype, folder)
    components = components or PARAMETERS["table3"][phenotype]["components"]
    model = ZOOM(
        expression,
        observed,
        nulls,
        best_comp=components,
        cv=10,
        seed=123,
        n_jobs=paths.n_jobs,
    )
    prefix = f"{folder}/{phenotype}"
    try:
        model.PLS_report = data.csv(paths, f"{prefix}/PLS_report.csv")
        model.weight_perm = data.csv(paths, f"{prefix}/weight_perm.csv")
        model.sign_perm = data.csv(paths, f"{prefix}/sign_perm.csv")
    except FileNotFoundError:
        legacy = data.csv(paths, f"{prefix}/gene_rep_{phenotype}.csv")
        coefficient = "BETA" if "BETA" in legacy else "RC"
        model.PLS_report = pd.DataFrame(
            {
                "p_perm": legacy.p_perm_vip,
                "Weight": legacy.VIP.abs(),
                "Sign": np.where(legacy[coefficient] > 0, 1, -1),
            }
        )
        model.weight_perm = data.csv(paths, f"{prefix}/VIP_perm_{phenotype}.csv").abs()
        coefficients = data.csv(paths, f"{prefix}/BETA_perm_{phenotype}.csv")
        model.sign_perm = coefficients.gt(0).astype(int) * 2 - 1
    for name in ["PLS_report", "weight_perm", "sign_perm"]:
        setattr(model, name, data.align(getattr(model, name), model.expression.columns))
    return model


def single_cell_model(paths, stage1, adata=None):
    """Reuse the cached GSS matrix; raw input is processed only when it is absent."""
    import scanpy as sc
    from zoom import ZOOM_SC

    if adata is None:
        adata = sc.read_h5ad(paths.input("dataset_reannot/adult_ctx_gss.h5ad"))
    model = ZOOM_SC(
        adata,
        stage1.expression,
        stage1.SBP,
        stage1.SBP_perm,
        best_comp=stage1.best_comp,
        processed=True,
        DS=paths.input("HCPMMP/DS_HCPMMP.csv"),
        seed=123,
        n_jobs=paths.n_jobs,
    )
    for name in ["PLS_report", "weight_perm", "sign_perm"]:
        setattr(model, name, getattr(stage1, name))
    return model


def score_phenotype(
    paths,
    model,
    phenotype,
    gene_size,
    directions=(True, False),
    min_score=3,
    folder="HCPMMP",
    return_controls=False,
):
    """Score both directions on the same object without recomputing GSS."""
    output = pd.DataFrame(index=model.adata.obs_names)
    for positive in directions:
        model.get_SBP_score(
            direction=positive,
            gene_size=gene_size,
            fdr_method="group_bh",
            alpha=0.1,
            group="Subcluster",
            min_score=min_score,
            return_ctrl_norm_score=return_controls,
        )
        name = phenotype + ("+" if positive else "-")
        output[name] = model.SBP_scores.norm_score
        output[name + "_sig"] = model.SBP_scores.sig_score
        model.SBP_scores.to_csv(
            paths.result(f"{folder}/{phenotype}/{name}_full_scores.csv")
        )
    output.to_csv(paths.result(f"{folder}/{phenotype}/{phenotype}_scores.csv"))
    return output


def gene_size_diagnostic(paths, stage1, sizes=None, prediction_repeats=101):
    """Repeat the historical Supplementary Fig. 9 procedure, including component selection."""
    from zoom import ZOOM

    sizes = PARAMETERS["gene_sizes"] if sizes is None else sizes
    ranked = stage1.PLS_report.sort_values(
        ["p_perm", "Weight"], ascending=[True, False]
    )
    records = []
    for size in sizes:
        genes = [
            gene
            for sign in [-1, 1]
            for gene in ranked[ranked.Sign == sign].head(size).index
        ]
        model = ZOOM(
            stage1.expression.loc[:, genes],
            stage1.SBP,
            stage1.SBP_perm,
            best_comp=None,
            cv=10,
            seed=123,
            n_jobs=paths.n_jobs,
        )
        model.cv_PLSR(repeats_cv=30, repeats_pred=prediction_repeats)
        records.append(
            {
                "Input gene size": size,
                "Q2": model.PLS_Q2,
                "components": model.best_comp,
                "selected_genes": len(genes),
            }
        )
    return pd.DataFrame(records).set_index("Input gene size")


def export_cell_metadata(paths):
    """Export original annotations and coordinates without fitting a new embedding."""
    import anndata as ad

    reference = ad.read_h5ad(
        paths.input("dataset_reannot/adult_ctx_gss.h5ad"), backed="r"
    )
    try:
        frame = (
            reference.obs[["Class", "Subcluster"]]
            .rename(columns={"Class": "Cluster"})
            .copy()
        )
        groups = {
            "EX-IT": ["L2/3 IT", "L3-5 IT", "L5/6 IT", "L5/6 IT Car3"],
            "EX-NIT": ["L5 ET", "L5/6 NP", "L6 CT", "L6b"],
            "INH-CGE": ["LAMP5", "PAX6", "SNCG", "VIP"],
            "INH-MGE": ["Chandelier", "PVALB", "SST"],
            "NN": ["Astrocyte", "Microglia", "Oligodendrocyte", "OPC", "Vascular"],
        }
        mapping = {
            cluster: group for group, clusters in groups.items() for cluster in clusters
        }
        frame["Supercluster"] = frame.Cluster.astype(str).map(mapping)
        if frame.Supercluster.isna().any():
            raise ValueError(
                "The reference contains cell types absent from the published annotation map."
            )
        frame["Cluster"] = frame.Cluster.astype(str).replace(
            {"L6 CT": "L6 CT & L6b", "L6b": "L6 CT & L6b"}
        )
        frame[["UMAP1", "UMAP2"]] = reference.obsm["X_umap"]
        frame.to_csv(paths.result("source_data/sc_dataset/sc_dataset.csv"))
        return frame
    finally:
        reference.file.close()


def subcluster_quantiles(paths, scores, metadata=None):
    metadata = data.cells(paths) if metadata is None else metadata
    scores = data.align(scores, metadata.index)
    columns = [
        "FG1+",
        "FG1-",
        "FG2+",
        "FG2-",
        "megtheta+",
        "Myelin+",
        "deltaMT+",
        "oxygen+",
    ]
    output = scores[columns].groupby(metadata.Subcluster, observed=True).quantile(0.95)
    aliases = {
        "Astrocyte": "Astro",
        "Chandelier": "Chnc",
        "Microglia": "Micro",
        "Oligodendrocyte": "Oligo",
        "Vascular": "Vasc",
    }
    output.index = [
        aliases.get(label.rsplit("_", 1)[0], label.rsplit("_", 1)[0])
        + "_"
        + label.rsplit("_", 1)[1]
        for label in output.index.astype(str)
    ]
    output.to_csv(paths.result("source_data/SBPs/subclusyer_scores_95th.csv"))
    return output


def logistic_genes(
    paths, cluster, direction=False, clip_gss=15, score_file="HCPMMP/FG2/FG2_scores.csv"
):
    """Rank genes separating the published significant and comparison cells."""
    import scanpy as sc

    reference = sc.read_h5ad(paths.input("dataset_reannot/adult_ctx_gss.h5ad"))
    adata = reference[reference.obs.Class == cluster].copy()
    del reference
    adata.X = adata.layers["gss"].copy()
    if clip_gss is not None:
        if hasattr(adata.X, "data") and not isinstance(adata.X, np.ndarray):
            adata.X.data = np.minimum(adata.X.data, clip_gss)
        else:
            adata.X = np.minimum(adata.X, clip_gss)
    scores = data.align(data.csv(paths, score_file), adata.obs_names)
    significance = scores["FG2" + ("+" if direction else "-") + "_sig"].notna()
    adata.obs["Significant"] = pd.Categorical(np.where(significance, "Sig", "Others"))
    if significance.sum() < 2 or (~significance).sum() < 2:
        raise ValueError(
            "Both cell groups require at least two cells for gene ranking."
        )
    sc.tl.rank_genes_groups(
        adata,
        groupby="Significant",
        method="logreg",
        groups=["Sig"],
        reference="Others",
        max_iter=10000,
    )
    output = sc.get.rank_genes_groups_df(adata, group="Sig").set_index("names")[
        ["scores"]
    ]
    name = cluster.replace("L5/6", "L56")
    output.to_csv(paths.result(f"DEG/{name}_rank.csv"))
    return output


def read_gmt(path):
    sets = {}
    with Path(path).open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3:
                sets[fields[0]] = fields[2:]
    return sets


def gsea(paths, cell_type="L56 IT Car3", permutation_num=1000):
    import gseapy as gp

    ontology = "Molecular_Function" if cell_type == "PVALB" else "Biological_Process"
    ranking = data.csv(paths, f"DEG/{cell_type}_rank.csv").iloc[:, 0]
    result = gp.prerank(
        rnk=ranking,
        gene_sets=read_gmt(paths.input(f"DEG/GMT/GO_{ontology}_2025.gmt")),
        threads=paths.n_jobs,
        min_size=50,
        max_size=300,
        permutation_num=permutation_num,
        seed=123,
        outdir=None,
        verbose=False,
    )
    result.res2d.to_csv(
        paths.result(f"DEG/DEG_GSEA/{cell_type}_{ontology}.csv"), index=False
    )
    return result
