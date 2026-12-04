"""Extended Data figure panels."""
import numpy as np
import pandas as pd

from . import data, plots
from .sources import table
from .figure_main import (
    simulation_maps,
    simulation_surfaces,
    phenotype_maps,
    pathways,
    gene_dotplot,
    gsea_curves,
    supplied_asset,
)


def simulation_correlations(paths):
    first = table(paths, "fig2", "Fig 2c", usecols="A:D", nrows=137)
    second = table(paths, "ed2", "Extended Data Fig 2c", usecols="A:E", nrows=137)
    frame = first.join(second)
    correlations = frame.corr(method="pearson")
    ax = plots.heatmap(
        correlations,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        label="Pearson correlation",
        figsize=(5, 4),
    )
    return plots.finish(paths, ax.figure, "ed2_b", correlations)


def additional_simulations(paths):
    simulation_maps(paths, ["L6CT", "SST", "Micro", "Oligo_VLMC"], "ed2_c")
    return simulation_surfaces(paths, "ed2")


def subcluster_markers(paths):
    frame = table(paths, "ed3", "Extended Data Fig 3b", index_col=None)
    means = frame.pivot(index="Group", columns="Gene", values="mean_expression")
    fractions = frame.pivot(index="Group", columns="Gene", values="expression_fraction")
    # Preserve the marker order used in the source table.
    order = frame.Gene.drop_duplicates()
    return plots.dotplot(paths, means.loc[:, order], fractions.loc[:, order], "ed3_b")


def subcluster_surfaces(paths):
    frame = table(paths, "ed3", "Extended Data Fig 3c")
    return plots.parcel_surface(paths, frame, "ed3_c", cmap="magma")


def subcluster_correlations(paths, scores=False):
    if scores:
        metadata = data.cells(paths)
        index = metadata.index[metadata.Cluster == "L3-5 IT"]
        frame = data.align(
            data.csv(paths, "Revision/SBP_simulation/L35_subcluster.csv"), index
        )
    else:
        frame = table(paths, "ed3", "Extended Data Fig 3c")
    correlations = frame.corr(method="pearson")
    ax = plots.heatmap(
        correlations,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        label="Pearson correlation",
        figsize=(4, 3.5),
    )
    return plots.finish(paths, ax.figure, "ed3_e" if scores else "ed3_d", correlations)


def subcluster_boxes(paths):
    frame = table(paths, "ed3", "Extended Data Fig 3f")
    if len(frame) != 49:
        raise ValueError(
            "Expected seven simulations and seven subclusters (49 summaries)."
        )
    figures = []
    for i in range(7):
        figures.append(
            plots.summary_boxes(
                paths,
                frame.iloc[i * 7 : (i + 1) * 7],
                f"ed3_f_{i + 1}",
                ylabel="Normalized ZOOM score",
            )
        )
    return figures


def additional_phenotypes(paths, panel):
    columns = {
        "a": ["FG1+", "FG1+_sig", "FG1-", "FG1-_sig"],
        "b": ["megtheta+", "megtheta+_sig", "megtheta-", "megtheta-_sig"],
        "c": ["oxygen+", "oxygen+_sig"],
        "e": ["Myelin+", "Myelin+_sig"],
        "f": ["deltaMT+", "deltaMT+_sig"],
    }[panel]
    phenotype_maps(paths, columns, f"ed4_{panel}_umap")
    column = {"a": "UTG", "b": "MEGtheta", "c": "CMRO2", "e": "T1/T2", "f": "deltaMT"}[
        panel
    ]
    frame = table(paths, "ed4", "Extended Data Fig 4a,b,c,e,f", header=2, usecols="A:F")
    return plots.parcel_surface(
        paths, frame[[column]], f"ed4_{panel}_surface", cmap="magma"
    )


def key_gene_maps(paths, gene):
    columns = [gene + "_X", gene + "_gss"]
    frame = data.cell_values(paths, "source_data/ExFig5/adata_expression.csv", columns)
    panel = "c" if gene == "TMEM196" else "d"
    plots.embedding(paths, frame, columns, f"ed5_{panel}_umap", cmap="magma_r")
    surface = table(paths, "ed5", "Extended Data Fig 5c,d", header=2, usecols="A:C")
    return plots.parcel_surface(
        paths, surface[[gene]], f"ed5_{panel}_surface", cmap="magma"
    )


def nr4a2(paths):
    frame = data.gene_values(paths, ["NR4A2"])
    plots.embedding(paths, frame, ["NR4A2"], "ed6_a_human", cmap="magma_r")
    # The mouse atlas export retains the author's selected cells and original UMAP.
    try:
        mouse = data.csv(paths, "figure_assets/mouse_nr4a2.csv")
    except FileNotFoundError:
        import warnings
        from .figure_main import supplied_asset

        warnings.warn(
            "Mouse cell-level export is unavailable; retaining the original author panel. "
            "This mouse panel is an asset, not a recomputed UMAP.",
            stacklevel=2,
        )
        return supplied_asset(paths, "ed6_a_mouse")
    plots.embedding(
        paths, mouse, ["Supertype"], "ed6_a_mouse_supertype", categorical=True
    )
    return plots.embedding(
        paths, mouse, ["Nr4a2"], "ed6_a_mouse_expression", cmap="magma_r"
    )


def mouse_counts(paths, panel):
    frame = table(
        paths,
        "ed6",
        f"Extended Data Fig 6{panel}",
        index_col=None,
        usecols="A:B",
        nrows=4,
    )
    labels = {
        "c": "Mean Itga11 puncta per Satb2+ CaMKII+ cell",
        "e": "Mean Itga11 puncta per Ctip2+ CaMKII+ cell",
        "g": "Mean Itga11 puncta per Nurr1+ CaMKII+ cell",
    }
    return plots.animal_points(paths, frame, f"ed6_{panel}", labels[panel])
