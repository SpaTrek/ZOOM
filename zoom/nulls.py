"""Spatial surrogate adapters with explicit geometry and spatial identifiers."""
from numbers import Integral
from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy import sparse
from joblib import cpu_count


def available_cpus(n_jobs=-1):
    """Respect process affinity, scheduler allocation and the requested limit."""
    if not isinstance(n_jobs, Integral) or n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be -1 or a positive integer.")
    limits = [cpu_count()]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        limits.append(int(os.environ["SLURM_CPUS_PER_TASK"]))
    return max(1, min(limits + ([] if n_jobs == -1 else [n_jobs])))


def canonical_method(method):
    """Resolve documented method aliases without changing the selected model."""
    if callable(method):
        return method
    aliases = {
        "spin": "spin",
        "spins": "spin",
        "alexander_bloch": "spin",
        "brainsmash": "brainsmash",
        "brain_smash": "brainsmash",
        "burt2020": "brainsmash",
        "msr": "msr",
        "moran": "msr",
        "moran_spectral_randomization": "msr",
        "eigen": "eigenstrapping",
        "eigenstrap": "eigenstrapping",
        "eigenstrapping": "eigenstrapping",
        "precomputed": "precomputed",
    }
    key = str(method).lower().replace("-", "_").replace(" ", "_")
    if key not in aliases:
        raise ValueError(
            "method must be spin, brainsmash, eigenstrapping, msr, precomputed, or a callable."
        )
    return aliases[key]


def _array(value, name):
    if value is None:
        raise ValueError(f"{name} is required for this spatial null model.")
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if path.suffix == ".npy":
            return np.load(path, mmap_mode="r", allow_pickle=False)
        if path.suffix == ".npz":
            return sparse.load_npz(path)
        if path.suffix == ".csv":
            return pd.read_csv(path, index_col=0)
        return np.loadtxt(path)
    return value


def _phenotype(data):
    if isinstance(data, (str, os.PathLike)):
        data = pd.read_csv(data, index_col=0)
    if isinstance(data, pd.DataFrame):
        if data.shape[1] != 1:
            raise ValueError("SBP must contain exactly one phenotype column.")
        data = data.iloc[:, 0]
    if not isinstance(data, pd.Series):
        values = np.asarray(data)
        if values.ndim != 1:
            raise ValueError(
                "SBP must be a one-dimensional array, Series or one-column DataFrame."
            )
        data = pd.Series(values)
    if not data.index.is_unique or data.index.hasnans:
        raise ValueError("SBP must have unique, nonmissing spatial identifiers.")
    values = data.to_numpy(dtype=float, copy=True)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(
            "SBP must contain finite values at two or more spatial locations."
        )
    return values, data.index.copy()


def _matrix(value, labels, name, square=True):
    value = _array(value, name)
    if isinstance(value, pd.DataFrame):
        if not value.index.is_unique or not value.columns.is_unique:
            raise ValueError(f"{name} must have unique spatial labels.")
        if square:
            if set(value.index) != set(labels) or set(value.columns) != set(labels):
                raise ValueError(
                    f"{name} must contain exactly the SBP spatial labels on both axes."
                )
            value = value.loc[labels, labels]
        else:
            if set(value.index) != set(labels):
                raise ValueError(f"{name} rows must match the SBP spatial labels.")
            value = value.loc[labels]
        value = value.to_numpy()
    if not sparse.issparse(value):
        value = np.asarray(value)
    expected = (len(labels), len(labels))
    if (
        value.ndim != 2
        or value.shape[0] != len(labels)
        or (square and value.shape != expected)
    ):
        raise ValueError(
            f"{name} has incompatible shape {value.shape} for {len(labels)} spatial locations."
        )
    values = value.data if sparse.issparse(value) else value
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")
    return value


def _result(values, labels, n_perm, permutation_axis=1):
    if permutation_axis not in (0, 1):
        raise ValueError("permutation_axis must be 0 or 1.")
    values = _array(values, "surrogates")
    if isinstance(values, pd.DataFrame):
        values = values.T if permutation_axis == 0 else values
        if not values.index.is_unique or set(values.index) != set(labels):
            raise ValueError("Surrogate spatial identifiers must match SBP exactly.")
        if not values.columns.is_unique:
            raise ValueError("Surrogate columns must be unique.")
        values = values.loc[labels].to_numpy()
    else:
        values = np.asarray(values)
        if n_perm == 1 and values.ndim == 1:
            values = values[:, None] if permutation_axis == 1 else values[None, :]
        values = values.T if permutation_axis == 0 else values
    if values.shape != (len(labels), n_perm):
        raise ValueError(
            f"Expected {len(labels)} spatial locations × {n_perm} permutations; got {values.shape}. Set permutation_axis explicitly for imported arrays."
        )
    if not np.isfinite(values).all():
        raise ValueError(
            "Surrogates contain nonfinite values; check the map, mask and spatial geometry."
        )
    return pd.DataFrame(
        values, index=labels, columns=[f"Perm{i + 1}" for i in range(n_perm)]
    )


def generate_nulls(
    SBP, method="spin", n_perm=1000, seed=123, n_jobs=-1, *, null_kwargs=None
):
    """Generate spatial null maps for parcels, vertices or registered voxels.

    Parameters
    ----------
    SBP : Series, DataFrame, array or CSV path
        One finite phenotype value per spatial location. DataFrame/Series labels
        define the output row order and must match downstream expression data.
    method : str or callable
        ``spin``, ``brainsmash``, ``eigenstrapping``, ``msr`` or ``precomputed``.
        A callable receives ``(values, n_perm=, seed=, n_jobs=, **null_kwargs)``
        and returns spatial locations × permutations, optionally as a DataFrame.
    n_perm : int
        Number of surrogate maps.
    seed : int
        Seed passed to the selected backend; global NumPy state is not changed.
    n_jobs : int
        Worker limit, capped by the available CPU allocation. MSR randomization
        is serial; its eigendecomposition uses the requested BLAS thread limit.
    null_kwargs : dict
        Model-specific geometry and backend options. Spin requires ``coords``
        and optionally ``hemis`` (0/1); BrainSMASH requires distance matrix ``D``
        and optionally its sorted ``index`` for the Sampled backend; MSR requires
        spatial weights ``w``; Eigenstrapping requires ``emodes`` and ``evals``
        or ``surface``. Imported maps use ``surrogates`` and an explicit
        ``permutation_axis`` (1 by default). Geometry must describe the same
        spatial locations and mask as SBP. See the modular-input tutorial.

    Returns
    -------
    DataFrame
        Spatial locations × permutations, ready for ``ZOOM(..., SBP_perm=...)``.
        Backend provenance is recorded in ``attrs['spatial_null']``.
    """
    if not isinstance(n_perm, Integral) or isinstance(n_perm, bool) or n_perm < 1:
        raise ValueError("n_perm must be a positive integer.")
    if (
        not isinstance(seed, Integral)
        or isinstance(seed, bool)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed must be an integer in [0, 2**32).")
    if null_kwargs is not None and not isinstance(null_kwargs, dict):
        raise TypeError("null_kwargs must be a dictionary.")
    options = dict(null_kwargs or {})
    reserved = set(options).intersection(
        {"seed", "random_state", "n_perm", "n_rep", "n_jobs"}
    )
    if reserved:
        raise ValueError(
            f"Set seed, n_perm and n_jobs through generate_nulls, not null_kwargs: {sorted(reserved)}"
        )
    values, labels = _phenotype(SBP)
    method = canonical_method(method)
    workers = available_cpus(n_jobs)
    axis = 1
    backend = (
        method if isinstance(method, str) else getattr(method, "__name__", "callable")
    )
    if callable(method):
        surrogates = method(
            values.copy(), n_perm=n_perm, seed=seed, n_jobs=workers, **options
        )
    elif method == "precomputed":
        surrogates = options.pop("surrogates", None)
        axis = options.pop("permutation_axis", 1)
        if options:
            raise TypeError(f"Unknown precomputed options: {sorted(options)}")
    elif method == "spin":
        from neuromaps.nulls.spins import gen_spinsamples

        coords = _matrix(options.pop("coords", None), labels, "coords", square=False)
        if coords.shape[1] != 3:
            raise ValueError(
                "Spin coordinates must have shape (n_locations, 3) on a sphere."
            )
        hemis = np.asarray(options.pop("hemis", np.zeros(len(values), dtype=int)))
        if hemis.shape != (len(values),) or not np.isin(hemis, [0, 1]).all():
            raise ValueError(
                "hemis must contain one hemisphere code (0 or 1) per location."
            )
        indices = gen_spinsamples(coords, hemis, n_rotate=n_perm, seed=seed, **options)
        if isinstance(indices, tuple):
            raise ValueError(
                "Spin return_cost is not supported; request surrogate maps only."
            )
        surrogates = values[indices]
    elif method == "brainsmash":
        try:
            from brainsmash.mapgen.base import Base
            from brainsmash.mapgen.sampled import Sampled
        except ImportError as error:
            raise ImportError(
                "Install spatial null dependencies with pip install '.[spatial]'."
            ) from error
        indices = options.pop("index", None)
        distance_input = _array(options.pop("D", None), "D")
        if indices is not None and isinstance(distance_input, pd.DataFrame):
            raise TypeError(
                "Sampled D and index must be positional arrays in SBP order, not labeled tables."
            )
        distances = _matrix(distance_input, labels, "D", square=indices is None)
        if sparse.issparse(distances) or np.any(distances < 0):
            raise ValueError(
                "BrainSMASH requires a dense, nonnegative distance matrix."
            )
        if indices is None:
            generator = Base(values, distances, seed=seed, n_jobs=workers, **options)
            backend = "brainsmash.Base"
        else:
            if isinstance(indices, pd.DataFrame):
                raise TypeError(
                    "Sampled indices use positional row numbers; supply arrays in SBP order."
                )
            indices = np.asarray(_array(indices, "index"))
            if (
                indices.shape != distances.shape
                or not np.isfinite(indices).all()
                or np.any(indices != np.floor(indices))
                or np.any(indices < 0)
                or np.any(indices >= len(values))
            ):
                raise ValueError(
                    "index must match D and contain valid integer row indices into SBP."
                )
            if np.any(np.diff(distances, axis=1) < 0):
                raise ValueError(
                    "Sampled D must be sorted along rows, with matching index entries."
                )
            generator = Sampled(
                values,
                distances,
                indices.astype(int, copy=False),
                seed=seed,
                n_jobs=workers,
                **options,
            )
            backend = "brainsmash.Sampled"
        surrogates, axis = generator(n=n_perm), 0
    elif method == "msr":
        try:
            from brainspace.null_models import MoranRandomization
        except ImportError as error:
            raise ImportError(
                "Install spatial null dependencies with pip install '.[spatial]'."
            ) from error
        from threadpoolctl import threadpool_limits

        weights = _matrix(options.pop("w", None), labels, "w")
        difference = weights - weights.T
        difference = difference.data if sparse.issparse(difference) else difference
        if not np.allclose(difference, 0, atol=1e-10):
            raise ValueError("MSR spatial weights must be symmetric.")
        options.setdefault("tol", 1e-6)
        with threadpool_limits(limits=workers):
            generator = MoranRandomization(n_rep=n_perm, random_state=seed, **options)
            generator.fit(weights)
            surrogates = generator.randomize(values)
        axis = 0
    else:
        try:
            from ._eigenstrapping import SeededSurfaceEigenstrapping
        except ImportError as error:
            raise ImportError(
                "Install eigenstrapping to generate eigenmode-based null maps."
            ) from error
        modes, eigenvalues = options.pop("emodes", None), options.pop("evals", None)
        if (modes is None) != (eigenvalues is None):
            raise ValueError("Supply emodes and evals together.")
        if modes is not None:
            modes = _matrix(modes, labels, "emodes", square=False)
            eigenvalues = np.asarray(_array(eigenvalues, "evals"))
            if (
                eigenvalues.ndim != 1
                or len(eigenvalues) != modes.shape[1]
                or not np.isfinite(eigenvalues).all()
                or np.any(eigenvalues <= 0)
                or np.any(np.diff(eigenvalues) < 0)
            ):
                raise ValueError(
                    "evals must be positive, ascending and match the nonconstant emodes columns."
                )
            options.setdefault("num_modes", len(eigenvalues))
            if not isinstance(options["num_modes"], Integral) or not 1 <= options[
                "num_modes"
            ] <= len(eigenvalues):
                raise ValueError(
                    "num_modes must be a positive integer no greater than the supplied mode count."
                )
        elif options.get("surface") is None:
            raise ValueError(
                "Eigenstrapping requires a surface or precomputed emodes and evals."
            )
        # The input contract already excludes missing vertices; zero is a valid value.
        options.setdefault("medial", np.ones(len(values), dtype=bool))
        if options.get("use_nn") and options.get("eigen_perms") is None:
            raise ValueError(
                "Automatic nearest-neighbor eigen permutations do not propagate the seed in the tested backend. Supply fixed eigen_perms or use a custom generator."
            )
        generator = SeededSurfaceEigenstrapping(
            values,
            emodes=modes,
            evals=eigenvalues,
            seed=seed,
            n_jobs=workers,
            **options,
        )
        surrogates, axis = generator(n=n_perm), 0
    output = _result(surrogates, labels, n_perm, axis)
    output.attrs["spatial_null"] = {
        "method": backend,
        "seed": int(seed),
        "n_perm": int(n_perm),
        "n_jobs": workers,
    }
    return output
