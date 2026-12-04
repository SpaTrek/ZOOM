"""Spatial-null preparation retained from the revision validation notebook."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import nibabel as nib
from typing import Any, Dict, Optional, Union, Tuple
from neuromaps.images import load_data
from neuromaps.nulls.spins import (
    gen_spinsamples,
    get_parcel_centroids,
    load_spins,
    spin_data,
    spin_parcels,
)
from zoom.prepare import fetch_atlas, fetch_medial_wall
from zoom.data_loader import get_vertex_num, load_gii, load_parc


def _load_null_array(
    array: Union[os.PathLike, np.ndarray], name: str, mmap_mode: Optional[str] = None
) -> np.ndarray:
    if isinstance(array, (str, os.PathLike)):
        path = os.fspath(array)
        if path.endswith(".npy"):
            array = np.load(path, mmap_mode=mmap_mode)
        else:
            array = np.loadtxt(path)
    elif array is None:
        raise ValueError(f"`{name}` is required for the selected null method.")
    return np.asarray(array)


def _merge_null_kwargs(
    null_kwargs: Optional[Dict[str, Any]], method_kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    merged_kwargs = {}
    if null_kwargs is not None:
        if not isinstance(null_kwargs, dict):
            raise TypeError("`null_kwargs` must be a dictionary.")
        merged_kwargs.update(null_kwargs)
    merged_kwargs.update(method_kwargs)
    return merged_kwargs


def _canonical_null_method(null_method: str) -> str:
    method = null_method.lower().replace("-", "_").replace(" ", "_")
    method_alias = {
        "spin": "spin",
        "spins": "spin",
        "alexander_bloch": "spin",
        "alexander_bloch_spin": "spin",
        "brainsmash": "brainsmash",
        "brain_smash": "brainsmash",
        "burt2020": "brainsmash",
        "eigen": "eigenstrapping",
        "eigenstrap": "eigenstrapping",
        "eigenstrapping": "eigenstrapping",
        "surface_fit": "eigenstrapping",
        "msr": "msr",
        "moran": "msr",
        "moran_randomization": "msr",
        "moran_spectral_randomization": "msr",
    }
    if method not in method_alias:
        raise ValueError(
            "`null_method` must be one of 'spin', 'brainsmash', 'eigenstrapping' or 'msr'."
        )
    return method_alias[method]


def _parcel_mean(
    surf_data: np.ndarray, parc_data: np.ndarray, parc_labels: list
) -> np.ndarray:
    parc_values = np.full((len(parc_labels),), np.nan)
    for i in range(len(parc_labels)):
        label = parc_labels[i]
        label_idx = np.where(parc_data == label)[0]
        label_values = surf_data[label_idx]
        parc_values[i] = np.mean(label_values)
    return parc_values


def _normalize_surrogates(
    surrogates: np.ndarray, n_valid: int, n_perm: int
) -> np.ndarray:
    surrogates = np.asarray(surrogates)
    if surrogates.ndim != 2:
        raise ValueError("Spatial null model must return a 2D surrogate array.")
    if surrogates.shape == (n_valid, n_perm):
        return surrogates
    if surrogates.shape == (n_perm, n_valid):
        return surrogates.T
    raise ValueError(
        f"Spatial null model returned an array with incompatible shape. Expected ({n_valid}, {n_perm}) or ({n_perm}, {n_valid}), got {surrogates.shape}."
    )


def _surrogates_to_parcels(
    surrogates: np.ndarray,
    valid_mask: np.ndarray,
    parc_data: np.ndarray,
    parc_labels: list,
    n_perm: int,
) -> np.ndarray:
    surrogates = _normalize_surrogates(surrogates, valid_mask.sum(), n_perm)
    surr_surf = np.full((valid_mask.shape[0], n_perm), np.nan)
    surr_surf[valid_mask, :] = surrogates
    surr_parc = np.full((len(parc_labels), n_perm), np.nan)
    for p in range(n_perm):
        surr_parc[:, p] = _parcel_mean(surr_surf[:, p], parc_data, parc_labels)
    return surr_parc


def _spin_surrogates(
    SBP_data_valid: np.ndarray,
    atlas: str,
    density: str,
    hemi: str,
    medial_wall: np.ndarray,
    vertex_num: int,
    n_perm: int,
    seed: int,
) -> np.ndarray:
    surfaces = fetch_atlas(atlas, density)["sphere"]
    (coords, hemis) = get_parcel_centroids(surfaces, method="surface")
    coords = coords[:vertex_num, :]
    coords = np.delete(coords, medial_wall, axis=0)
    hemis = hemis[:vertex_num]
    hemis = np.delete(hemis, medial_wall)
    spins = gen_spinsamples(coords, hemis, n_rotate=n_perm, seed=seed)
    spins = load_spins(spins)
    return load_data(SBP_data_valid)[spins]


def _brainsmash_surrogates(
    SBP_data_valid: np.ndarray, n_perm: int, seed: int, kwargs: Dict[str, Any]
) -> np.ndarray:
    try:
        from brainsmash.mapgen.sampled import Sampled
    except ImportError as exc:
        raise ImportError("BrainSMASH nulls require the `brainsmash` package.") from exc
    D = _load_null_array(kwargs.get("D"), "D", mmap_mode=kwargs.get("mmap_mode"))
    index = _load_null_array(
        kwargs.get("index"), "index", mmap_mode=kwargs.get("mmap_mode")
    )
    n_jobs = kwargs.get("n_jobs", -1)
    sampled_kwargs = kwargs.get("sampled_kwargs", {})
    call_kwargs = kwargs.get("call_kwargs", {})
    random_state = np.random.get_state()
    np.random.seed(seed)
    try:
        sampled = Sampled(SBP_data_valid, D, index, n_jobs=n_jobs, **sampled_kwargs)
        surrogates = sampled(n=n_perm, **call_kwargs)
    finally:
        np.random.set_state(random_state)
    return surrogates


def _eigenstrapping_surrogates(
    SBP_data_valid: np.ndarray,
    medial_wall: np.ndarray,
    vertex_num: int,
    n_perm: int,
    kwargs: Dict[str, Any],
) -> np.ndarray:
    try:
        from eigenstrapping import fit
    except ImportError as exc:
        raise ImportError(
            "Eigenstrapping nulls require the `eigenstrapping` package."
        ) from exc
    D = _load_null_array(kwargs.get("D"), "D", mmap_mode=kwargs.get("mmap_mode"))
    index = _load_null_array(
        kwargs.get("index"), "index", mmap_mode=kwargs.get("mmap_mode")
    )
    emodes = _load_null_array(kwargs.get("emodes"), "emodes")
    evals = _load_null_array(kwargs.get("evals"), "evals")
    if emodes.shape[0] == vertex_num:
        emodes = np.delete(emodes, medial_wall, axis=0)
    elif emodes.shape[0] != SBP_data_valid.shape[0]:
        raise ValueError(
            "`emodes` must have either full-surface vertices or valid vertices after medial wall removal."
        )
    n_modes = kwargs.get("n_modes")
    if n_modes is None:
        n_modes = min(emodes.shape[1], evals.shape[0])
    surface_fit_kwargs = kwargs.get("surface_fit_kwargs", {})
    return fit.surface_fit(
        x=SBP_data_valid,
        D=D,
        index=index,
        emodes=emodes,
        evals=evals,
        num_modes=n_modes,
        nsurrs=n_perm,
        resample=kwargs.get("resample", True),
        medial=kwargs.get("medial", np.ones(SBP_data_valid.shape[0], dtype=np.int32)),
        return_data=True,
        n_jobs=kwargs.get("n_jobs", -1),
        use_cholmod=kwargs.get("use_cholmod", False),
        **surface_fit_kwargs,
    )


def _msr_surrogates(
    SBP_data_valid: np.ndarray,
    atlas: str,
    density: str,
    hemi: str,
    medial_wall: np.ndarray,
    vertex_num: int,
    n_perm: int,
    seed: int,
    kwargs: Dict[str, Any],
) -> np.ndarray:
    msr = kwargs.get("msr", kwargs.get("msr_model"))
    if msr is not None:
        return msr.randomize(SBP_data_valid)
    try:
        from brainspace.mesh.mesh_io import read_surface
        from brainspace.mesh import mesh_elements as me
        from brainspace.null_models import MoranRandomization
    except ImportError as exc:
        raise ImportError("MSR nulls require the `brainspace` package.") from exc
    w = kwargs.get("w", kwargs.get("weight_matrix"))
    if w is None:
        if hemi not in ["L", "lh", "left"]:
            raise ValueError(
                "Automatic MSR weight-matrix construction currently supports one hemisphere. Pass a pre-fitted `msr` or `w` for `hemi='both'`."
            )
        surface = kwargs.get("surface", None)
        if surface is None:
            if atlas != "fsLR":
                raise ValueError(
                    "Automatic MSR surface fetching is supported for fsLR. Pass `surface`, `w` or a pre-fitted `msr` for other atlases."
                )
            from neuromaps.datasets import fetch_fslr

            surfaces = fetch_fslr(density=density)["midthickness"]
            surface = surfaces[0]
        if isinstance(surface, (str, os.PathLike)):
            surf = read_surface(str(surface))
        else:
            surf = surface
        valid_mask = np.ones(vertex_num, dtype=bool)
        valid_mask[medial_wall] = False
        w = me.get_ring_distance(surf, n_ring=kwargs.get("n_ring", 1), mask=valid_mask)
        w.data = 1.0 / w.data
        w.eliminate_zeros()
    msr_kwargs = kwargs.get("msr_kwargs", {})
    msr = MoranRandomization(
        n_rep=n_perm,
        procedure=kwargs.get("procedure", "singleton"),
        spectrum=kwargs.get("spectrum", "nonzero"),
        tol=kwargs.get("tol", 1e-06),
        random_state=kwargs.get("random_state", seed),
        **msr_kwargs,
    )
    msr.fit(w)
    return msr.randomize(SBP_data_valid)


def process_SBP(
    SBP: Union[os.PathLike, tuple, nib.gifti.gifti.GiftiImage],
    parcellation: Union[os.PathLike, tuple, nib.gifti.gifti.GiftiImage],
    atlas: str,
    density: str,
    hemi: str,
    n_perm: int,
    seed: int,
    *,
    null_method: str = "spin",
    null_kwargs: Optional[Dict[str, Any]] = None,
    **method_kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    medial_wall = np.asarray(fetch_medial_wall(atlas, density, hemi)).astype(int)
    vertex_num = get_vertex_num(atlas, density, hemi)
    SBP_data = load_gii(SBP, atlas, density, hemi)
    SBP_data[medial_wall] = np.full((len(medial_wall),), np.nan)
    valid_mask = np.ones(vertex_num, dtype=bool)
    valid_mask[medial_wall] = False
    SBP_data_valid = SBP_data[valid_mask]
    parc_data = load_parc(parcellation, atlas, density, hemi)
    parc_labels = list(np.unique(parc_data).astype(np.int16))
    SBP_parc = _parcel_mean(SBP_data, parc_data, parc_labels)
    df_SBP_parc = pd.DataFrame(SBP_parc, index=parc_labels, columns=["SBP"])
    method = _canonical_null_method(null_method)
    kwargs = _merge_null_kwargs(null_kwargs, method_kwargs)
    if method == "spin":
        surrogates = _spin_surrogates(
            SBP_data_valid, atlas, density, hemi, medial_wall, vertex_num, n_perm, seed
        )
    elif method == "brainsmash":
        surrogates = _brainsmash_surrogates(SBP_data_valid, n_perm, seed, kwargs)
    elif method == "eigenstrapping":
        surrogates = _eigenstrapping_surrogates(
            SBP_data_valid, medial_wall, vertex_num, n_perm, kwargs
        )
    elif method == "msr":
        surrogates = _msr_surrogates(
            SBP_data_valid,
            atlas,
            density,
            hemi,
            medial_wall,
            vertex_num,
            n_perm,
            seed,
            kwargs,
        )
    surr_parc = _surrogates_to_parcels(
        surrogates, valid_mask, parc_data, parc_labels, n_perm
    )
    df_surr_parc = pd.DataFrame(
        surr_parc, index=parc_labels, columns=[f"Perm{i + 1}" for i in range(n_perm)]
    )
    return (df_SBP_parc, df_surr_parc)
