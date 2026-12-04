"""Generate the ground-truth cell-type and subcluster spatial phenotypes."""
import numpy as np
import pandas as pd
from . import data
from .simulation_algorithms import (
    make_ap_gradient,
    simulate_spatial_phenotype,
    simulate_mixed_spatial_phenotype,
)

SINGLE_TYPES = ["L2/3 IT", "L6 CT & L6b", "VIP", "SST", "Astrocyte", "Microglia"]
SINGLE_NAMES = ["L23IT", "L6CT", "VIP", "SST", "Astro", "Micro"]


def markers(paths, subclusters=False):
    filename = "L35_Subcluster_marker.csv" if subclusters else "CellTypeMarker.csv"
    frame = data.csv(paths, "Revision/SBP_simulation/" + filename)
    return {
        group: list(part.head(20)["names"])
        for group, part in frame.groupby("group", sort=False)
    }


def generate(paths, mode="single", weight=None):
    """Preserve the original component weights, seed order, and spatial kernel."""
    expression = data.csv(paths, "HCPMMP/expression_HCPMMP.csv")
    centroids = data.csv(paths, "HCPMMP/centroids.csv")
    ap = make_ap_gradient(centroids, expression.index, y_col="y", flip=False)
    gene_sets = markers(paths, subclusters=(mode == "subclusters"))
    results = {}
    if mode in ["single", "subclusters"]:
        names = SINGLE_NAMES if mode == "single" else [f"L35_{i}" for i in range(1, 8)]
        groups = SINGLE_TYPES if mode == "single" else names
        biological = 0.5 if weight is None else weight
        weights = {
            "bio": biological,
            **{key: (1 - biological) / 3 for key in ["ap", "spatial", "iid"]},
        }
        for i, (name, group) in enumerate(zip(names, groups), 1):
            seed = (12345 if mode == "single" else 123) * i
            phenotype, components, metadata = simulate_spatial_phenotype(
                expression,
                gene_sets[group],
                centroids,
                ap_gradient=ap,
                weights=weights,
                module_method="mean",
                spatial_length_scale=35,
                seed=seed,
                name="",
            )
            results[name] = (phenotype, components, seed)
    elif mode == "mixed":
        pairs = [("L2/3 IT", "Astrocyte"), ("Oligodendrocyte", "Vascular")]
        for i, (name, pair) in enumerate(zip(["L23IT_Astro", "Oligo_VLMC"], pairs), 1):
            first = 0.35 if weight is None else weight
            phenotype, components, metadata = simulate_mixed_spatial_phenotype(
                expression,
                {"M1": gene_sets[pair[0]], "M2": gene_sets[pair[1]]},
                {"M1": first, "M2": 0.7 - first},
                centroids,
                spatial_weight=0.15,
                iid_weight=0.15,
                spatial_length_scale=35,
                seed=1234 * i,
                name="",
                orthogonalize_spatial_noise=True,
            )
            results[name] = (phenotype, components, 1234 * i)
    else:
        raise ValueError("mode must be single, mixed, or subclusters.")
    return results


def write_inputs(paths, results, mode="single", weight=None, n_permutations=1000):
    from neuromaps.nulls.spins import get_parcel_centroids, gen_spinsamples
    from zoom.prepare import fetch_atlas

    expression = data.csv(paths, "HCPMMP/expression_HCPMMP.csv")
    atlas = tuple(
        paths.input(
            f"HCPMMP/standard_parc/atl-MMPAll_space-fslr32k_hemi-{hemi}_deterministic.label.gii"
        )
        for hemi in ["L", "R"]
    )
    coordinates, hemispheres = get_parcel_centroids(
        fetch_atlas("fsLR", "32k")["sphere"], atlas, method="surface"
    )
    indices = expression.index.to_numpy(int) - 1
    coordinates, hemispheres = coordinates[indices], hemispheres[indices]
    folder = "L35_subcluster" if mode == "subclusters" else "CellTypeMixed"
    for name, (phenotype, components, seed) in results.items():
        spins = gen_spinsamples(
            coordinates, hemispheres, n_rotate=n_permutations, seed=seed
        )
        base = name if weight is None else f"{name}_{weight:.1f}"
        prefix = f"HCPMMP/{folder}/{name}/{base}"
        phenotype.to_frame("SBP").to_csv(paths.result(prefix + "_HCPMMP.csv"))
        pd.DataFrame(
            phenotype.to_numpy()[spins],
            index=phenotype.index,
            columns=[f"Perm{i+1}" for i in range(n_permutations)],
        ).to_csv(paths.result(prefix + "_spin_HCPMMP.csv"))
        components.to_csv(paths.result(prefix + "_components.csv"))
