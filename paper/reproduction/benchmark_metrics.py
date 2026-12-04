"""Numerical routines retained from the published study notebooks.

Source: Revision/simulation_ZOOM.ipynb; cells [42, 51].
The numerical expressions are unchanged; comments and formatting are simplified.
"""
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def _as_list(x):
    if isinstance(x, str):
        return [x]
    elif isinstance(x, (list, tuple, set)):
        return list(x)
    else:
        raise TypeError(
            "Each ground-truth entry should be a str or a list/tuple/set of str."
        )


def _safe_auroc(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_score)


def _safe_auprc(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    if y_true.sum() == 0:
        return np.nan
    return average_precision_score(y_true, y_score)


def normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def evaluate_single_task_score(
    scores,
    cell_type,
    target_cell_types,
    summary_stat="median",
    target_strategy="combined",
    min_cells_per_celltype=20,
    eps=1e-08,
):
    target_cell_types = _as_list(target_cell_types)
    if summary_stat not in {"mean", "median"}:
        raise ValueError("summary_stat must be 'mean' or 'median'.")
    if target_strategy not in {"combined", "worst_target"}:
        raise ValueError("target_strategy must be 'combined' or 'worst_target'.")
    cell_type = cell_type.reindex(scores.index)
    df = pd.DataFrame({"score": scores, "cell_type": cell_type}).dropna(
        subset=["score", "cell_type"]
    )
    df["is_target"] = df["cell_type"].isin(target_cell_types)
    n_total = len(df)
    n_target_cells = int(df["is_target"].sum())
    n_non_target_cells = int((~df["is_target"]).sum())
    if n_target_cells == 0:
        raise ValueError(
            f"No target cells found for target_cell_types={target_cell_types}."
        )
    if n_non_target_cells == 0:
        raise ValueError(
            f"No non-target cells found for target_cell_types={target_cell_types}."
        )
    y_true = df["is_target"].astype(int).values
    y_score = df["score"].values
    auroc = _safe_auroc(y_true, y_score)
    auprc = _safe_auprc(y_true, y_score)
    group_stats = (
        df.groupby("cell_type")["score"]
        .agg(
            n="size",
            mean="mean",
            median="median",
            std="std",
            q25=lambda x: np.quantile(x, 0.25),
            q75=lambda x: np.quantile(x, 0.75),
        )
        .copy()
    )
    group_stats["is_target_type"] = group_stats.index.isin(target_cell_types)
    group_stats["summary_score"] = group_stats[summary_stat]
    valid_group_stats = group_stats[group_stats["n"] >= min_cells_per_celltype].copy()
    valid_target_stats = valid_group_stats[valid_group_stats["is_target_type"]].copy()
    valid_non_target_stats = valid_group_stats[
        ~valid_group_stats["is_target_type"]
    ].copy()
    if valid_target_stats.empty:
        raise ValueError(
            f"No target cell type has enough cells after filtering by min_cells_per_celltype={min_cells_per_celltype}."
        )
    if valid_non_target_stats.empty:
        raise ValueError(
            f"No non-target cell type has enough cells after filtering by min_cells_per_celltype={min_cells_per_celltype}."
        )
    if target_strategy == "combined":
        target_scores = df.loc[df["is_target"], "score"].values
        if summary_stat == "mean":
            target_score = np.mean(target_scores)
        else:
            target_score = np.median(target_scores)
        effective_target_type = "|".join(target_cell_types)
    elif target_strategy == "worst_target":
        effective_target_type = valid_target_stats["summary_score"].idxmin()
        target_score = valid_target_stats.loc[effective_target_type, "summary_score"]
        target_scores = df.loc[df["cell_type"] == effective_target_type, "score"].values
    best_non_target_type = valid_non_target_stats["summary_score"].idxmax()
    best_non_target_score = valid_non_target_stats.loc[
        best_non_target_type, "summary_score"
    ]
    best_non_target_scores = df.loc[
        df["cell_type"] == best_non_target_type, "score"
    ].values
    raw_margin = target_score - best_non_target_score
    target_sd = np.std(target_scores, ddof=1)
    best_non_target_sd = np.std(best_non_target_scores, ddof=1)
    pooled_sd = np.sqrt((target_sd**2 + best_non_target_sd**2) / 2)
    standardized_margin = raw_margin / (pooled_sd + eps)
    standardized_top2_margin_01 = normal_cdf(standardized_margin / math.sqrt(2))
    if target_strategy == "combined":
        rank_scores = pd.concat(
            [
                pd.Series({effective_target_type: target_score}, name="summary_score"),
                valid_non_target_stats["summary_score"],
            ]
        )
    else:
        rank_scores = valid_group_stats["summary_score"]
    target_rank = int(
        rank_scores.rank(ascending=False, method="min").loc[effective_target_type]
    )
    metrics = {
        "target_cell_types": target_cell_types,
        "target_strategy": target_strategy,
        "effective_target_type": effective_target_type,
        "n_total_cells": n_total,
        "n_target_cells": n_target_cells,
        "n_non_target_cells": n_non_target_cells,
        "target_score": float(target_score),
        "best_non_target_type": best_non_target_type,
        "best_non_target_score": float(best_non_target_score),
        "raw_top2_margin": float(raw_margin),
        "pooled_sd": float(pooled_sd),
        "standardized_top2_margin": float(standardized_margin),
        "standardized_top2_margin_01": float(standardized_top2_margin_01),
        "target_rank": target_rank,
        "top1_correct": bool(target_rank == 1),
        "AUROC": float(auroc),
        "AUPRC": float(auprc),
    }
    group_stats = group_stats.sort_values("summary_score", ascending=False)
    return (metrics, group_stats)


def evaluate_score_dataframe(
    score_df,
    task_ground_truth,
    cell_type,
    summary_stat="median",
    target_strategy="combined",
    min_cells_per_celltype=20,
    eps=1e-08,
    return_group_stats=False,
):
    if isinstance(task_ground_truth, pd.Series):
        task_ground_truth = task_ground_truth.to_dict()
    missing_tasks = set(task_ground_truth.keys()) - set(score_df.columns)
    if len(missing_tasks) > 0:
        raise ValueError(
            f"These tasks are in task_ground_truth but not in score_df.columns: {sorted(missing_tasks)}"
        )
    all_metrics = []
    group_stats_dict = {}
    for task, target_cell_types in task_ground_truth.items():
        (metrics, group_stats) = evaluate_single_task_score(
            scores=score_df[task],
            cell_type=cell_type,
            target_cell_types=target_cell_types,
            summary_stat=summary_stat,
            target_strategy=target_strategy,
            min_cells_per_celltype=min_cells_per_celltype,
            eps=eps,
        )
        metrics["task"] = task
        all_metrics.append(metrics)
        if return_group_stats:
            group_stats_dict[task] = group_stats
    benchmark_df = pd.DataFrame(all_metrics)
    first_cols = [
        "task",
        "target_cell_types",
        "target_strategy",
        "effective_target_type",
    ]
    other_cols = [c for c in benchmark_df.columns if c not in first_cols]
    benchmark_df = benchmark_df[first_cols + other_cols]
    benchmark_df = benchmark_df.sort_values(
        by=["top1_correct", "standardized_top2_margin", "AUROC"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    if return_group_stats:
        return (benchmark_df, group_stats_dict)
    return benchmark_df


def _sample_var_safe(x, ddof=1):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return 0.0
    return float(np.var(x, ddof=ddof))


def _pooled_sd_from_groups(target_scores, non_target_scores, eps=1e-08):
    target_scores = np.asarray(target_scores, dtype=float)
    non_target_scores = np.asarray(non_target_scores, dtype=float)
    target_scores = target_scores[~np.isnan(target_scores)]
    non_target_scores = non_target_scores[~np.isnan(non_target_scores)]
    n_t = len(target_scores)
    n_n = len(non_target_scores)
    if n_t == 0 or n_n == 0:
        return np.nan
    var_t = _sample_var_safe(target_scores, ddof=1)
    var_n = _sample_var_safe(non_target_scores, ddof=1)
    denom_df = n_t + n_n - 2
    if denom_df <= 0:
        return np.nan
    pooled_var = ((n_t - 1) * var_t + (n_n - 1) * var_n) / denom_df
    pooled_sd = np.sqrt(max(pooled_var, 0.0))
    return float(pooled_sd + eps)


def evaluate_single_bulk_task(
    scores, target_cell_types, target_summary="mean", higher_is_better=True, eps=1e-08
):
    target_cell_types = _as_list(target_cell_types)
    if target_summary not in {"mean", "median", "worst"}:
        raise ValueError("target_summary must be one of {'mean', 'median', 'worst'}.")
    scores = scores.dropna().astype(float)
    missing_targets = sorted(set(target_cell_types) - set(scores.index))
    if len(missing_targets) > 0:
        raise ValueError(
            f"These target cell types are missing from scores.index: {missing_targets}"
        )
    if higher_is_better:
        oriented_scores = scores.copy()
    else:
        oriented_scores = -scores.copy()
    target_mask = oriented_scores.index.isin(target_cell_types)
    target_scores = oriented_scores.loc[target_mask]
    non_target_scores = oriented_scores.loc[~target_mask]
    if len(non_target_scores) == 0:
        raise ValueError("No non-target cell types are available.")
    if target_summary == "mean":
        target_score = float(target_scores.mean())
        effective_target_type = "|".join(target_cell_types)
    elif target_summary == "median":
        target_score = float(target_scores.median())
        effective_target_type = "|".join(target_cell_types)
    elif target_summary == "worst":
        target_score = float(target_scores.min())
        effective_target_type = target_scores.idxmin()
    best_non_target_type = non_target_scores.idxmax()
    best_non_target_score = float(non_target_scores.loc[best_non_target_type])
    raw_margin = target_score - best_non_target_score
    pooled_sd = _pooled_sd_from_groups(
        target_scores=target_scores.values,
        non_target_scores=non_target_scores.values,
        eps=eps,
    )
    standardized_margin = raw_margin / pooled_sd
    if target_summary in {"mean", "median"}:
        rank_scores = pd.concat(
            [pd.Series({effective_target_type: target_score}), non_target_scores]
        )
    else:
        rank_scores = oriented_scores.copy()
    rank_scores = rank_scores.sort_values(ascending=False)
    target_rank = int(
        rank_scores.rank(ascending=False, method="min").loc[effective_target_type]
    )
    top1_correct = bool(target_rank == 1)
    metrics = {
        "target_cell_types": target_cell_types,
        "target_summary": target_summary,
        "effective_target_type": effective_target_type,
        "n_cell_types": int(len(oriented_scores)),
        "n_target_cell_types": int(len(target_scores)),
        "n_non_target_cell_types": int(len(non_target_scores)),
        "target_score": float(target_score),
        "best_non_target_type": best_non_target_type,
        "best_non_target_score": float(best_non_target_score),
        "raw_top2_margin": float(raw_margin),
        "pooled_sd": float(pooled_sd),
        "standardized_margin": float(standardized_margin),
        "target_rank": target_rank,
        "top1_correct": top1_correct,
    }
    return (metrics, rank_scores)


def evaluate_bulk_score_dataframe(
    bulk_score_df,
    task_ground_truth,
    target_summary="mean",
    higher_is_better=True,
    eps=1e-08,
    return_ranked_scores=False,
):
    if isinstance(task_ground_truth, pd.Series):
        task_ground_truth = task_ground_truth.to_dict()
    missing_tasks = sorted(set(task_ground_truth.keys()) - set(bulk_score_df.columns))
    if len(missing_tasks) > 0:
        raise ValueError(
            f"These tasks are in task_ground_truth but not in bulk_score_df.columns: {missing_tasks}"
        )
    all_metrics = []
    ranked_scores_dict = {}
    for task, target_cell_types in task_ground_truth.items():
        (metrics, ranked_scores) = evaluate_single_bulk_task(
            scores=bulk_score_df[task],
            target_cell_types=target_cell_types,
            target_summary=target_summary,
            higher_is_better=higher_is_better,
            eps=eps,
        )
        metrics["task"] = task
        all_metrics.append(metrics)
        if return_ranked_scores:
            ranked_scores_dict[task] = ranked_scores
    benchmark_df = pd.DataFrame(all_metrics)
    first_cols = [
        "task",
        "target_cell_types",
        "target_summary",
        "effective_target_type",
    ]
    other_cols = [c for c in benchmark_df.columns if c not in first_cols]
    benchmark_df = benchmark_df[first_cols + other_cols]
    benchmark_df = benchmark_df.sort_values(
        by=["top1_correct", "standardized_margin"], ascending=[False, False]
    ).reset_index(drop=True)
    if return_ranked_scores:
        return (benchmark_df, ranked_scores_dict)
    return benchmark_df
