"""Random-gene control used in the published null benchmark."""
import scanpy as sc

import anndata as ad

import numpy as np

import pandas as pd

import gseapy as gp

import os

from scipy.stats import gmean, rankdata

from multiprocessing import Pool

from tqdm import tqdm

import scipy.sparse as sp

from joblib import Parallel, delayed

import subprocess

from typing import Tuple, Union, Optional, Dict, Any


def select_ctrl_random_gene(
    ctrl_weight,
    weight_perm: pd.DataFrame,
    gene_rep: pd.DataFrame,
    weight_key: str,
    gene_size: int,
    n_jobs: int,
    seed: int,
) -> Tuple[dict, dict]:
    n_perm = weight_perm.shape[1]

    def select_ctrl_p(p):
        gene_rep_p = gene_rep.sample(frac=1, random_state=seed * p)
        ctrl_list = list(gene_rep_p.head(gene_size).index)
        return (p, ctrl_list)

    results = Parallel(n_jobs=n_jobs)(
        (delayed(select_ctrl_p)(p) for p in range(n_perm))
    )
    dic_ctrl_list = {}
    dic_ctrl_weight = {}
    for p, genes in results:
        dic_ctrl_list[p] = genes
        dic_ctrl_weight[p] = ctrl_weight
    return (dic_ctrl_list, dic_ctrl_weight)


def _compute_raw_score(
    adata: ad.AnnData, gene_list: list, gene_weight: list, weight_opt: str
) -> Tuple[np.ndarray, np.ndarray]:
    gene_stats = adata.uns["GENE_STATS"]
    v_score_weight = gene_stats.loc[gene_list, weight_opt].values
    v_score_weight = v_score_weight * np.array(gene_weight)
    v_score_weight = v_score_weight / v_score_weight.sum()
    gene_idx = adata.var_names.get_indexer(gene_list)
    gene_idx = gene_idx[gene_idx >= 0]
    v_raw_score = adata.X[:, gene_idx].dot(v_score_weight).reshape([-1])
    return (v_raw_score, v_score_weight)


def _correct_background(
    v_raw_score: np.ndarray, mat_ctrl_raw_score: np.ndarray, v_var_ratio_c2t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    ind_zero_score = v_raw_score == 0
    ind_zero_ctrl_score = mat_ctrl_raw_score == 0
    v_raw_score = v_raw_score - v_raw_score.mean()
    mat_ctrl_raw_score = mat_ctrl_raw_score - mat_ctrl_raw_score.mean(axis=0)
    mat_ctrl_raw_score = mat_ctrl_raw_score / np.sqrt(v_var_ratio_c2t)
    v_mean = mat_ctrl_raw_score.mean(axis=1)
    v_std = mat_ctrl_raw_score.std(axis=1)
    v_norm_score = v_raw_score.copy()
    v_norm_score = (v_norm_score - v_mean) / v_std
    mat_ctrl_norm_score = ((mat_ctrl_raw_score.T - v_mean) / v_std).T
    v_norm_score = v_norm_score - v_norm_score.mean()
    mat_ctrl_norm_score = mat_ctrl_norm_score - mat_ctrl_norm_score.mean(axis=0)
    norm_score_min = min(v_norm_score.min(), mat_ctrl_norm_score.min())
    v_norm_score[ind_zero_score] = norm_score_min - 0.001
    mat_ctrl_norm_score[ind_zero_ctrl_score] = norm_score_min
    return (v_norm_score, mat_ctrl_norm_score)


def _get_p_from_empi_null(v_t: np.ndarray, v_t_null: np.ndarray) -> np.ndarray:
    v_t = np.array(v_t)
    v_t_null = np.array(v_t_null)
    v_t_null = np.sort(v_t_null)
    v_pos = np.searchsorted(v_t_null, v_t, side="left")
    v_p = (v_t_null.shape[0] - v_pos + 1) / (v_t_null.shape[0] + 1)
    return v_p


def score_cell_zoom_random_gene(
    adata: ad.AnnData,
    gene_rep: pd.DataFrame,
    weight_key: str,
    sign_key: str,
    p_perm_key: str,
    weight_perm: pd.DataFrame,
    sign_perm: pd.DataFrame,
    direction: bool,
    gene_size: int,
    ctrl_match_key: str,
    weight_opt: str,
    n_genebin: int,
    return_ctrl_raw_score: bool,
    return_ctrl_norm_score: bool,
    n_jobs: int,
    seed: int,
) -> pd.DataFrame:
    (n_cell, n_gene) = adata.shape
    gene_rep_ = gene_rep.copy()
    gene_rep_ = gene_rep_.sort_values(
        by=[p_perm_key, weight_key], ascending=[True, False]
    )
    gene_rep_ = (
        gene_rep_[gene_rep_[sign_key] > 0]
        if direction
        else gene_rep_[gene_rep_[sign_key] < 0]
    )
    gene_rep_ = gene_rep_.head(gene_size)
    gene_list = list(gene_rep_.index)
    gene_weight = gene_rep_[weight_key].to_numpy()
    assert (
        "GENE_STATS" in adata.uns
    ), "adata.uns['GENE_STATS'] not found, run `preprocess` first"
    gene_stats_set_expect = {"DS", "gss_max"}
    gene_stats_set = set(adata.uns["GENE_STATS"])
    assert (
        len(gene_stats_set_expect - gene_stats_set) == 0
    ), "One of 'DS', 'gss_max' not found in adata.uns['GENE_STATS'], run `preprocess` and `compute_gss` first"
    assert ctrl_match_key in adata.uns["GENE_STATS"], (
        "ctrl_match_key=%s not found in adata.uns['GENE_STATS']" % ctrl_match_key
    )
    assert weight_opt in adata.uns["GENE_STATS"], (
        "ctrl_match_key=%s not found in adata.uns['GENE_STATS']" % weight_opt
    )
    gene_stats = adata.uns["GENE_STATS"].copy()
    gene_stats["qbin"] = pd.qcut(
        gene_stats[ctrl_match_key], q=n_genebin, labels=False, duplicates="drop"
    )
    gene_stats_SBP = gene_stats.loc[gene_list]
    qbin_counts = dict(gene_stats_SBP["qbin"].value_counts())
    if gene_weight is not None:
        gene_weight = list(gene_weight)
    else:
        gene_weight = [1] * len(gene_list)
    (dic_ctrl_list, dic_ctrl_weight) = select_ctrl_random_gene(
        gene_weight, weight_perm, gene_rep, weight_key, gene_size, n_jobs, seed
    )
    (v_raw_score, v_score_weight) = _compute_raw_score(
        adata, gene_list, gene_weight, weight_opt
    )
    n_perm = weight_perm.shape[1]
    mat_ctrl_raw_score = np.zeros([n_cell, n_perm])
    mat_ctrl_weight = np.zeros([len(gene_list), n_perm])
    results = Parallel(n_jobs=n_jobs)(
        (
            delayed(_compute_raw_score)(
                adata, dic_ctrl_list[p], dic_ctrl_weight[p], weight_opt
            )
            for p in tqdm(range(n_perm), desc="Computing control scores")
        )
    )
    for p, (v_ctrl_raw_score, v_ctrl_weight) in enumerate(results):
        mat_ctrl_raw_score[:, p] = v_ctrl_raw_score
        mat_ctrl_weight[:, p] = v_ctrl_weight
    v_var_ratio_c2t = np.ones(n_perm)
    for p in range(n_perm):
        v_var_ratio_c2t[p] = (mat_ctrl_weight[:, p] ** 2).sum()
    v_var_ratio_c2t /= (v_score_weight**2).sum()
    (v_norm_score, mat_ctrl_norm_score) = _correct_background(
        v_raw_score, mat_ctrl_raw_score, v_var_ratio_c2t
    )
    p_perm = (1 + (mat_ctrl_norm_score.T >= v_norm_score).sum(axis=0)) / (1 + n_perm)
    pooled_p = _get_p_from_empi_null(v_norm_score, mat_ctrl_norm_score.flatten())
    dic_res = {
        "raw_score": v_raw_score,
        "norm_score": v_norm_score,
        "p_perm": p_perm,
        "pval": pooled_p,
    }
    if return_ctrl_raw_score:
        for i in range(n_perm):
            dic_res["ctrl_raw_score_%d" % i] = mat_ctrl_raw_score[:, i]
    if return_ctrl_norm_score:
        for i in range(n_perm):
            dic_res["ctrl_norm_score_%d" % i] = mat_ctrl_norm_score[:, i]
    df_res = pd.DataFrame(index=adata.obs.index, data=dic_res, dtype=np.float32)
    return df_res
