"""Numerical routines retained from the published study notebooks.

Source: Revision/SBP_simulation.ipynb; cells [2, 13].
The numerical expressions are unchanged; comments and formatting are simplified.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA


def zscore_1d(x, eps=1e-08):
    x = np.asarray(x, dtype=float)
    return (x - np.nanmean(x)) / (np.nanstd(x) + eps)


def intersect_genes(expression, genes):
    genes = [g.upper() for g in genes]
    colmap = {str(c).upper(): c for c in expression.columns}
    found = [colmap[g] for g in genes if g in colmap]
    return found


def module_score(
    expression, marker_genes, method="mean", min_genes=5, orient_positive=True
):
    genes_found = intersect_genes(expression, marker_genes)
    if len(genes_found) < min_genes:
        raise ValueError(
            f"Only {len(genes_found)} marker genes found in expression. Need at least {min_genes}. Found: {genes_found}"
        )
    Xg = expression[genes_found].copy()
    Xg = Xg.fillna(Xg.mean(axis=0))
    if method == "mean":
        score = Xg.mean(axis=1).values
    elif method == "pc1":
        pc1 = PCA(n_components=1).fit_transform(Xg.values).ravel()
        if orient_positive:
            marker_mean = Xg.mean(axis=1).values
            if np.corrcoef(pc1, marker_mean)[0, 1] < 0:
                pc1 = -pc1
        score = pc1
    else:
        raise ValueError("method must be 'mean' or 'pc1'.")
    score = pd.Series(zscore_1d(score), index=expression.index, name="module_score")
    return (score, genes_found)


def make_ap_gradient(centroids, region_index, y_col="y", flip=False):
    missing = [r for r in region_index if r not in centroids.index]
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} expression regions are missing from centroids. Examples: {missing[:10]}"
        )
    ap = centroids.loc[region_index, y_col].astype(float).values
    if flip:
        ap = -ap
    return pd.Series(zscore_1d(ap), index=region_index, name="AP_gradient")


def rbf_spatial_noise(
    centroids,
    region_index,
    length_scale=35.0,
    seed=1,
    kernel="exponential",
    nugget=1e-06,
):
    coords = centroids.loc[region_index, ["x", "y", "z"]].astype(float).values
    D = squareform(pdist(coords))
    if kernel == "exponential":
        K = np.exp(-D / length_scale)
    elif kernel == "gaussian":
        K = np.exp(-(D**2) / (2 * length_scale**2))
    else:
        raise ValueError("kernel must be 'exponential' or 'gaussian'.")
    K = K + np.eye(K.shape[0]) * nugget
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(K)
    noise = L @ rng.standard_normal(K.shape[0])
    return pd.Series(zscore_1d(noise), index=region_index, name="spatial_noise")


def simulate_spatial_phenotype(
    expression,
    marker_genes,
    centroids,
    ap_gradient=None,
    module_method="mean",
    weights=None,
    spatial_length_scale=35.0,
    seed=1,
    name="synthetic",
):
    if weights is None:
        weights = {"bio": 0.6, "ap": 0.3, "spatial": 0.2, "iid": 0.2}
    region_index = expression.index
    (bio, genes_found) = module_score(
        expression, marker_genes, method=module_method, min_genes=5
    )
    if ap_gradient is None:
        ap_gradient = make_ap_gradient(centroids, region_index)
    spatial = rbf_spatial_noise(
        centroids=centroids,
        region_index=region_index,
        length_scale=spatial_length_scale,
        seed=seed + 100,
    )
    rng = np.random.default_rng(seed)
    iid = pd.Series(
        zscore_1d(rng.standard_normal(len(region_index))),
        index=region_index,
        name="iid_noise",
    )
    y_raw = (
        weights.get("bio", 0.0) * bio
        + weights.get("ap", 0.0) * ap_gradient
        + weights.get("spatial", 0.0) * spatial
        + weights.get("iid", 0.0) * iid
    )
    y = pd.Series(zscore_1d(y_raw), index=region_index, name=name)
    components = pd.DataFrame(
        {
            f"{name}_phenotype": y,
            f"{name}_bio": bio,
            "AP_gradient": ap_gradient,
            f"{name}_spatial_noise": spatial,
            f"{name}_iid_noise": iid,
        },
        index=region_index,
    )
    info = {
        "name": name,
        "n_marker_genes_requested": len(marker_genes),
        "n_marker_genes_found": len(genes_found),
        "marker_genes_found": genes_found,
        "weights": weights,
        "module_method": module_method,
        "spatial_length_scale": spatial_length_scale,
        "seed": seed,
    }
    return (y, components, info)


def residualize(y, X, add_intercept=True):
    y = np.asarray(y, dtype=float)
    if X is None:
        return y
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if add_intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    return resid


def compute_mechanism_scores(
    expression, marker_sets, module_method="mean", min_genes=5
):
    scores = {}
    found_genes = {}
    for mech_name, genes in marker_sets.items():
        (score, genes_found) = module_score(
            expression=expression,
            marker_genes=genes,
            method=module_method,
            min_genes=min_genes,
        )
        scores[mech_name] = score
        found_genes[mech_name] = genes_found
    scores = pd.DataFrame(scores, index=expression.index)
    scores = scores.apply(zscore_1d, axis=0)
    return (scores, found_genes)


def simulate_mixed_spatial_phenotype(
    expression,
    marker_sets,
    mechanism_weights,
    centroids,
    spatial_weight=0.3,
    iid_weight=0.0,
    spatial_length_scale=35.0,
    module_method="mean",
    min_genes=5,
    seed=1,
    name="mixed_phenotype",
    orthogonalize_spatial_noise=True,
    orthogonalize_iid_noise=False,
):
    region_index = expression.index
    rng = np.random.default_rng(seed)
    (scores, found_genes) = compute_mechanism_scores(
        expression=expression,
        marker_sets=marker_sets,
        module_method=module_method,
        min_genes=min_genes,
    )
    missing_weights = set(scores.columns) - set(mechanism_weights.keys())
    if len(missing_weights) > 0:
        raise ValueError(f"Missing weights for mechanisms: {missing_weights}")
    extra_weights = set(mechanism_weights.keys()) - set(scores.columns)
    if len(extra_weights) > 0:
        raise ValueError(
            f"mechanism_weights contains mechanisms not in marker_sets: {extra_weights}"
        )
    bio_signal = np.zeros(len(region_index))
    weighted_components = {}
    for mech_name in scores.columns:
        w = mechanism_weights[mech_name]
        component = scores[mech_name].values
        weighted = w * component
        bio_signal += weighted
        weighted_components[f"weighted_{mech_name}"] = weighted
    bio_signal = zscore_1d(bio_signal)
    spatial_noise = rbf_spatial_noise(
        centroids=centroids,
        region_index=region_index,
        length_scale=spatial_length_scale,
        seed=seed + 100,
    ).values
    if orthogonalize_spatial_noise:
        spatial_noise = residualize(
            y=spatial_noise, X=scores.values, add_intercept=True
        )
    spatial_noise = zscore_1d(spatial_noise)
    iid_noise = rng.standard_normal(len(region_index))
    if orthogonalize_iid_noise:
        iid_noise = residualize(y=iid_noise, X=scores.values, add_intercept=True)
    iid_noise = zscore_1d(iid_noise)
    y_raw = bio_signal + spatial_weight * spatial_noise + iid_weight * iid_noise
    y = pd.Series(zscore_1d(y_raw), index=region_index, name=name)
    components = pd.DataFrame(index=region_index)
    components[f"{name}_phenotype"] = y
    components[f"{name}_bio_signal"] = bio_signal
    for mech_name in scores.columns:
        components[f"{mech_name}_score"] = scores[mech_name].values
        components[f"weighted_{mech_name}"] = weighted_components[
            f"weighted_{mech_name}"
        ]
    components[f"{name}_spatial_noise"] = spatial_noise
    components[f"{name}_iid_noise"] = iid_noise
    corr = components.corr()
    info = {
        "name": name,
        "mechanisms": list(scores.columns),
        "mechanism_weights": mechanism_weights,
        "spatial_weight": spatial_weight,
        "iid_weight": iid_weight,
        "module_method": module_method,
        "spatial_length_scale": spatial_length_scale,
        "seed": seed,
        "orthogonalize_spatial_noise": orthogonalize_spatial_noise,
        "orthogonalize_iid_noise": orthogonalize_iid_noise,
        "n_genes_found": {k: len(v) for (k, v) in found_genes.items()},
        "genes_found": found_genes,
        "component_correlation": corr,
    }
    return (y, components, info)
