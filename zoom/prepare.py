# -*- coding: utf-8 -*-
"""Prepare spatial phenotypes and configurable AHBA expression inputs for ZOOM."""

import numpy as np
import pandas as pd
import nibabel as nib
import abagen
import os
from pathlib import Path
from zoom.ahba import abagen_ctx
from zoom.nulls import generate_nulls, canonical_method, _array, _result, available_cpus
from neuromaps.datasets import fetch_atlas as _fetch_surface_atlas
from neuromaps.images import load_data
from neuromaps.nulls.spins import (
    gen_spinsamples,
    get_parcel_centroids,
    load_spins,
    spin_data,
    spin_parcels,
)
from typing import Union, Tuple
from zoom.data_loader import get_vertex_num, load_gii, load_parc


def fetch_atlas(
    atlas, density=None, url=None, data_dir=None, verbose=1, *, image=None, info=None
):
    """Return local HCP-MMP inputs for abagen, or fetch a neuromaps surface atlas.

    For ``atlas='HCP-MMP'``, supply ``image`` (a donor-ID-to-image dictionary,
    or another abagen-compatible atlas) and ``info`` (atlas metadata CSV or
    DataFrame). Returns ``{'image': image, 'info': info}``. ZOOM does not ship
    donor-specific parcellations or assume a remote dataset has matching labels.

    For other atlases, arguments are forwarded unchanged to neuromaps.fetch_atlas.
    """
    if atlas == "HCP-MMP":
        if image is None or info is None:
            raise ValueError(
                "HCP-MMP requires image= (local donor-specific atlas images) and "
                "info= (matching atlas metadata). These data are not bundled; "
                "see the preparation tutorial. Automatic HCP-MMP download is not available."
            )
        images = image.values() if isinstance(image, dict) else [image]
        for item in list(images) + [info]:
            for path in item if isinstance(item, tuple) else [item]:
                if isinstance(path, (str, os.PathLike)) and not Path(path).is_file():
                    raise FileNotFoundError(f"Atlas resource not found: {path}")
        return {"image": image, "info": info}
    if density is None:
        raise ValueError("density is required for neuromaps surface atlases.")
    return _fetch_surface_atlas(
        atlas, density, url=url, data_dir=data_dir, verbose=verbose
    )


def fetch_medial_wall(
    atlas: str,
    density: str,
    hemi: str,
    data_dir: os.PathLike = None,
    medial_wall_dir: os.PathLike = None,
) -> list:
    """
    Fetch indices of medial wall vertices.

    Parameters
    ----------
    atlas: {'fsaverage', 'fSLR', 'civet'} optional,
        Name of surface atlas on which `parcellation` is defined.
    density : str, optional
        Density of surface mesh on which `parcellation` is defined. Must becompatible
        with specified `atlas`.
    hemi: {'L','lh','left','both'} optional,
        Hemisphere used to perform downstream analyses.
    data_dir : path-like, optional
        neuromaps cache directory (otherwise its standard cache is used).
    medial_wall_dir : path-like, optional
        Use existing ``lh.medial_wall.{atlas}.{density}.txt`` and, for both
        hemispheres, ``rh.medial_wall.{atlas}.{density}.txt`` instead of
        neuromaps masks. These files contain zero-based vertex indices.

    Returns
    -------
    medial_wall : list
        Indices of medial wall vertices.
    """

    vertex_num = get_vertex_num(atlas, density, hemi="L")
    if hemi not in ["L", "lh", "left", "both"]:
        raise ValueError("hemi must be 'L', 'lh', 'left' or 'both'.")
    sides = ["lh"] if hemi != "both" else ["lh", "rh"]
    masks = (
        None
        if medial_wall_dir is not None
        else _fetch_surface_atlas(atlas, density, data_dir=data_dir)["medial"]
    )
    medial_wall = []
    for offset, side in enumerate(sides):
        if medial_wall_dir is not None:
            filename = (
                Path(medial_wall_dir) / f"{side}.medial_wall.{atlas}.{density}.txt"
            )
            values = np.atleast_1d(np.loadtxt(filename))
            if (
                not np.isfinite(values).all()
                or np.any(values != np.floor(values))
                or np.any(values < 0)
                or np.any(values >= vertex_num)
            ):
                raise ValueError(
                    f"Invalid zero-based medial-wall vertex indices in {filename}."
                )
            indices = values.astype(np.int64)
        else:
            mask = np.asarray(load_data(masks[offset])).ravel()
            if len(mask) != vertex_num or not np.isin(mask, [0, 1]).all():
                raise ValueError(
                    "Medial-wall mask must be binary and match the surface density."
                )
            # neuromaps supplies a *no*-medial-wall mask: zero identifies the wall.
            indices = np.flatnonzero(mask == 0)
        medial_wall.extend((np.unique(indices) + offset * vertex_num).tolist())
    return medial_wall


def process_SBP(
    SBP: Union[os.PathLike, tuple, nib.gifti.gifti.GiftiImage],
    parcellation: Union[os.PathLike, tuple, nib.gifti.gifti.GiftiImage],
    atlas: str,
    density: str,
    hemi: str,
    n_perm: int,
    seed: int,
    *,
    data_dir: os.PathLike = None,
    medial_wall_dir: os.PathLike = None,
    null_method="spin",
    null_kwargs=None,
    n_jobs=-1,
    medial_wall=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parcellate a surface phenotype and generate spatial surrogate maps.

    The default retains the published medial-wall-excluded Alexander-Bloch spin
    procedure. ``null_method`` also accepts ``brainsmash``, ``eigenstrapping``,
    ``msr``, ``precomputed`` or a callable; see :func:`zoom.nulls.generate_nulls`.
    ``null_kwargs`` supplies the geometry and options of the selected model.
    Distances, weights and eigenmodes must follow the ascending order of valid
    vertices after medial-wall removal. Eigenmodes with all surface vertices
    are subset automatically. Other matrices must already use the valid mask.

    ``data_dir`` selects the neuromaps cache. ``medial_wall_dir`` selects local
    index files; alternatively ``medial_wall`` provides zero-based indices.
    Non-medial missing phenotype values are rejected. Inputs are never modified.
    For a parcellated, voxel-level or custom-resolution phenotype, use
    ``generate_nulls`` directly with spatially registered expression data.

    Returns a one-column phenotype DataFrame and a parcels-by-permutations
    DataFrame. Background/medial-only parcels retain NaN as in the original
    interface; ZOOM aligns the retained expression regions by label.
    """
    from numbers import Integral

    if not isinstance(n_perm, Integral) or isinstance(n_perm, bool) or n_perm < 1:
        raise ValueError("n_perm must be a positive integer.")
    if (
        not isinstance(seed, Integral)
        or isinstance(seed, bool)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed must be an integer in [0, 2**32).")
    method = canonical_method(null_method)
    if null_kwargs is not None and not isinstance(null_kwargs, dict):
        raise TypeError("null_kwargs must be a dictionary.")
    options = dict(null_kwargs or {})
    if medial_wall is not None and medial_wall_dir is not None:
        raise ValueError("Supply medial_wall or medial_wall_dir, not both.")
    if medial_wall is None:
        medial_wall = fetch_medial_wall(atlas, density, hemi, data_dir, medial_wall_dir)
    vertex_num = get_vertex_num(atlas, density, hemi)
    wall = np.asarray(medial_wall)
    if (
        wall.ndim != 1
        or not np.isfinite(wall).all()
        or np.any(wall != np.floor(wall))
        or np.any(wall < 0)
        or np.any(wall >= vertex_num)
    ):
        raise ValueError("medial_wall must contain valid zero-based vertex indices.")
    wall = np.unique(wall.astype(int))
    mask = np.ones(vertex_num, dtype=bool)
    mask[wall] = False
    values = np.asarray(load_gii(SBP, atlas, density, hemi)).copy()
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(float)
    values[wall] = np.nan
    if mask.sum() < 2 or not np.isfinite(values[mask]).all():
        raise ValueError(
            "SBP must be finite outside the medial wall and contain at least two valid vertices."
        )
    parcel_data = np.asarray(load_parc(parcellation, atlas, density, hemi))
    if not np.isfinite(parcel_data).all() or np.any(
        parcel_data != np.floor(parcel_data)
    ):
        raise ValueError("Parcellation labels must be finite integers.")
    labels = np.unique(parcel_data).astype(np.int64)
    units = pd.Index(np.flatnonzero(mask), name="vertex")
    if method == "spin":
        if set(options).intersection({"seed", "n_rotate", "n_jobs", "return_cost"}):
            raise ValueError(
                "Set seed/n_perm/n_jobs through process_SBP; spin return_cost is unsupported."
            )
        surfaces = _fetch_surface_atlas(atlas, density, data_dir=data_dir)["sphere"]
        coords, hemis = get_parcel_centroids(surfaces, method="surface")
        coords, hemis = coords[:vertex_num][mask], hemis[:vertex_num][mask]
        spins = load_spins(
            gen_spinsamples(coords, hemis, n_rotate=n_perm, seed=seed, **options)
        )
        surrogate = _result(values[mask][spins], units, n_perm)
        surrogate.attrs["spatial_null"] = dict(
            method="spin",
            seed=int(seed),
            n_perm=int(n_perm),
            n_jobs=available_cpus(n_jobs),
        )
    else:
        if method == "eigenstrapping" and options.get("emodes") is not None:
            modes = _array(options["emodes"], "emodes")
            if modes.shape[0] == vertex_num:
                options["emodes"] = np.asarray(modes)[mask]
        surrogate = generate_nulls(
            pd.Series(values[mask], index=units),
            method=method,
            n_perm=n_perm,
            seed=seed,
            n_jobs=n_jobs,
            null_kwargs=options,
        )
    surface_nulls = np.full((vertex_num, n_perm), np.nan)
    surface_nulls[mask] = surrogate.to_numpy()
    observed = np.array(
        [np.mean(values[parcel_data == label]) for label in labels], dtype=float
    )
    nulls = np.array(
        [np.mean(surface_nulls[parcel_data == label], axis=0) for label in labels]
    )
    observed = pd.DataFrame(observed, index=labels, columns=["SBP"])
    nulls = pd.DataFrame(nulls, index=labels, columns=surrogate.columns)
    nulls.attrs.update(surrogate.attrs)
    return observed, nulls
