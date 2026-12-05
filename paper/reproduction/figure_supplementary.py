"""Supplementary figure panels and their numerical summaries."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from . import data, plots
from .sources import table

MODULE_COLORS = [
    "#f4c40f",
    "#fe9b00",
    "#d8443c",
    "#de597c",
    "#e87b89",
    "#9f5691",
    "#633372",
    "#1f6e9c",
    "#2b9b81",
    "#92c051",
]
SELECTED_SIZES = dict(
    zip(
        [
            "OPRM1",
            "OPRK1",
            "HTR1A",
            "HTR4",
            "GABRA5",
            "CNR1",
            "UTG",
            "SVG",
            "MEG",
            "CMRO2",
            "T1/T2",
            "MT",
        ],
        [30, 300, 30, 150, 50, 250, 150, 250, 150, 150, 50, 100],
    )
)


def simulation_weights(paths, panel):
    frame = table(paths, "supp1", f"Supplementary Fig 1{panel}")
    fig, ax = plt.subplots(figsize=(5, 3))
    for label, values in frame.iterrows():
        ax.plot(
            frame.columns.astype(float),
            values.to_numpy(float),
            "o-",
            ms=3,
            lw=0.8,
            label=label,
        )
    ax.set(
        xlabel="Cell-type signature weight"
        if panel == "a"
        else "Relative component weight",
        ylabel="Target margin score",
    )
    ax.legend(frameon=False, fontsize=7)
    # Retain the reference line in the archived plotting code; see provenance notes.
    ax.axhline(-1 if panel == "a" else 0, color=".7", ls="--", lw=0.6)
    return plots.finish(paths, fig, f"supp1_{panel}", frame)


def bulk_heatmap(paths, panel):
    frame = table(paths, "supp2", f"Supplementary Fig 2{panel}")
    if len(frame) != 38:
        raise ValueError("Expected 19 cell-type scores and 19 adjusted p-values.")
    scores = frame.iloc[:19].astype(float)
    pvalues = frame.iloc[19:38].astype(float)
    if not scores.index.equals(pvalues.index):
        raise ValueError(
            "Score and significance blocks use different cell-type orders."
        )
    ax = plots.heatmap(
        scores,
        cmap="rocket_r",
        vmin=0,
        vmax=1,
        stars=pvalues,
        label="Normalized score",
        figsize=(4, 5.5),
    )
    data.save_table(paths, pvalues, f"supp2_{panel}_fdr")
    return plots.finish(paths, ax.figure, f"supp2_{panel}", scores)


def receptor_stability(paths):
    frame = table(paths, "supp3", "Sheet1")
    candidates = [
        "HTR2A",
        "GRM5",
        "HTR1A",
        "HTR4",
        "CNR1",
        "OPRM1",
        "OPRK1",
        "CHRM1",
        "GABRA5",
        "HRH3",
        "DRD1",
        "DRD2",
        "SLC6A3",
    ]
    subset = frame.loc[candidates].sort_values("DS", ascending=False)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar(
        np.arange(len(subset)),
        subset.DS,
        color=np.where(subset.DS >= 0.5, "#69718c", "#bdbdc7"),
    )
    ax.axhline(0.5, color="#a94f5a", ls="--", lw=1)
    ax.set(
        xticks=np.arange(len(subset)),
        xticklabels=subset.index,
        ylabel="Differential stability",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontstyle="italic")
    return plots.finish(paths, fig, "supp3", subset)


def receptor_maps(paths):
    from .prepare import receptor_expression

    metadata = data.cells(paths)
    expression = data.align(receptor_expression(paths), metadata.index)
    scores = data.align(
        data.csv(paths, "source_data/Suppl/receptor_ZOOM.csv"), metadata.index
    )
    mapping = {"OPRM1": "MU", "OPRK1": "KAPPA"}
    surfaces = table(paths, "supp4", "Supplementary Fig 3", header=2)
    figures = []
    for gene in plots.RECEPTORS:
        frame = metadata.join(expression[[gene + "_X", gene + "_gss"]])
        frame["ZOOM"] = scores[mapping.get(gene, gene)]
        columns = ["ZOOM", gene + "_X", gene + "_gss"]
        figures.append(plots.embedding(paths, frame, columns, f"supp4_{gene}_umap"))
        plots.parcel_surface(
            paths, surfaces[[gene]], f"supp4_{gene}_surface", cmap="magma"
        )
    return figures


def receptor_ranks(paths):
    frames = [table(paths, "fig2", "Fig 2g")]
    frames.extend(table(paths, "supp5", f"Supplementary Fig 5{p}") for p in "abcde")
    winners = []
    for frame in frames:
        labels = frame.index.to_series().str.rsplit("_", n=1, expand=True)
        frame = frame.assign(Method=labels[0], Gene=labels[1])
        for gene, block in frame.groupby("Gene"):
            best = block.loc[block.Mean == block.Mean.max(), "Method"]
            if len(best) != 1:
                raise ValueError(
                    f"Tied best methods for {gene}; specify the tie rule before ranking."
                )
            winners.append(best.iloc[0])
    counts = pd.Series(winners).value_counts().reindex(plots.METHODS, fill_value=0)
    fig, ax = plt.subplots(figsize=(4, 2.8))
    counts.sort_values().plot.barh(ax=ax, color="#75879f")
    ax.set(xlabel="Number of highest mean correlations", ylabel="")
    return plots.finish(paths, fig, "supp5_f", counts.to_frame("Count"))


def module_network(paths, adhesion=False):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
    from .analysis import read_gmt

    nodes = table(paths, "supp6", "Supplementary Fig 6a")
    edges = data.csv(paths, "derived_network/Car3_edges.csv")
    palette = {f"L5/6 IT Car3-M{i+1}": color for i, color in enumerate(MODULE_COLORS)}
    selected = (
        set(
            read_gmt(paths.input("DEG/GMT/GO_Biological_Process_2025.gmt"))[
                "Cell-Matrix Adhesion (GO:0007160)"
            ]
        )
        if adhesion
        else set()
    )
    fig, ax = plt.subplots(figsize=(5, 5))
    edges = edges[edges.gene1.isin(nodes.index) & edges.gene2.isin(nodes.index)].copy()
    edges["module1"] = edges.gene1.map(nodes.module)
    edges["module2"] = edges.gene2.map(nodes.module)
    if adhesion:
        edges = edges[edges.gene1.isin(selected) & edges.gene2.isin(selected)]
    else:
        # Match ModuleUMAPPlot: within-module links to the 50 hubs, sampled per module.
        hubs = set(
            gene
            for _, block in nodes.groupby("module", sort=False)
            for gene in block.nlargest(50, "kME").index
        )
        edges = edges[
            (edges.module1 == edges.module2)
            & (edges.gene1.isin(hubs) | edges.gene2.isin(hubs))
        ]
        edges = edges.groupby("module1", sort=False).sample(
            frac=0.1, random_state=12345
        )
    edge_colors = np.array(
        [
            to_rgba(palette[first] if first == second else ".75")
            for first, second in zip(edges.module1, edges.module2)
        ]
    )
    for indices in edges.groupby("module1", sort=False).indices.values():
        weight = edges.iloc[indices].weight.to_numpy()
        spread = np.ptp(weight)
        scaled = (weight - weight.min()) / spread if spread else np.ones(len(weight))
        edge_colors[indices, 3] = 0.25 * scaled
    segments = np.stack(
        [
            nodes.loc[edges.gene1, ["UMAP1", "UMAP2"]].to_numpy(),
            nodes.loc[edges.gene2, ["UMAP1", "UMAP2"]].to_numpy(),
        ],
        axis=1,
    )
    ax.add_collection(
        LineCollection(
            segments, colors=edge_colors, linewidths=0.3, rasterized=True, zorder=1
        )
    )
    label_blocks = []
    for module, block in nodes.groupby("module", sort=False):
        ax.scatter(
            block.UMAP1,
            block.UMAP2,
            color=palette[module],
            s=6,
            alpha=0.7,
            linewidths=0,
            label=module.rsplit("-", 1)[1],
            rasterized=True,
            zorder=2,
        )
        labels = (
            block.loc[block.index.isin(selected)]
            if adhesion
            else block.nlargest(2, "kME")
        )
        if adhesion:
            ax.scatter(
                labels.UMAP1,
                labels.UMAP2,
                c=palette[module],
                s=labels.kME.clip(lower=0) * 200,
                marker="D",
                edgecolors="black",
                linewidths=0.5,
                zorder=3,
            )
        label_blocks.append(labels)
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.axis("off")
    _network_labels(ax, pd.concat(label_blocks))
    ax.legend(
        frameon=False,
        markerscale=2,
        fontsize=7,
        loc="upper left",
        bbox_to_anchor=(1, 1),
    )
    return plots.finish(paths, fig, "supp6_a" if adhesion else "supp7_a_network", nodes)


def _network_labels(ax, labels):
    """Place gene labels deterministically without overlapping other labels."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    occupied = []
    for gene, row in labels.iterrows():
        position = (row.UMAP1, row.UMAP2)
        for distance in (5, 13, 23, 35, 48):
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1), (0, -1)):
                text = ax.annotate(
                    gene,
                    position,
                    xytext=(dx * distance, dy * distance),
                    textcoords="offset points",
                    ha="left" if dx >= 0 else "right",
                    va="bottom" if dy >= 0 else "top",
                    fontsize=6,
                    fontstyle="italic",
                    zorder=4,
                )
                box = text.get_window_extent(renderer).expanded(1.08, 1.15)
                inside = bounds.contains(box.x0, box.y0) and bounds.contains(
                    box.x1, box.y1
                )
                if inside and not any(box.overlaps(previous) for previous in occupied):
                    break
                text.remove()
            else:
                continue
            break
        else:
            text = ax.annotate(gene, position, fontsize=6, fontstyle="italic", zorder=4)
            box = text.get_window_extent(renderer)
        occupied.append(box)


def module_eigengenes(paths, restricted=True, module6=False):
    metadata = data.cells(paths)
    if restricted:
        metadata = metadata.loc[metadata.Cluster == "L5/6 IT Car3"]
    mes = data.align(data.csv(paths, "source_data/hdWGCNA/MEs.csv"), metadata.index)
    scores = data.align(
        data.csv(paths, "source_data/SBPs/SBP_scores.csv"), metadata.index
    )
    columns = ["L5/6 IT Car3-M6"] if module6 else list(mes)
    frame = metadata.join(mes[columns]).assign(SVG_negative=scores["FG2-"])
    summary = []
    for column in columns:
        valid = frame[[column, "SVG_negative"]].dropna()
        result = stats.pearsonr(valid[column], valid.SVG_negative)
        summary.append(
            {
                "Module": column,
                "r": result.statistic,
                "p": result.pvalue,
                "n_cells": len(valid),
            }
        )
    name = "supp6_b" if module6 else ("supp7_e" if restricted else "supp7_d")
    data.save_table(
        paths, pd.DataFrame(summary).set_index("Module"), name + "_correlations"
    )
    if restricted:
        columns += ["SVG_negative"]
    return plots.embedding(paths, frame, columns, name, cmap="viridis", ncols=3)


def module6_network(paths):
    import shutil

    target = paths.figure("supp7_a_m6.pdf")
    shutil.copyfile(paths.input("derived_network/M6_network.pdf"), target)
    return target


def gwas_terms(paths):
    frame = table(paths, "supp6", "Supplementary Fig 6c")
    # These are the seven neurobehavioral terms displayed in the published panel.
    terms = [
        "Lack of Perseverance",
        "Asd, Adhd, Bd, Mdd, And Schizophrenia (Combined)",
        "Restless Legs Syndrome",
        "Verbal Declarative Memory",
        "Cortical Volume",
        "General Risk Tolerance (Mtag)",
        "Attention Deficit Hyperactivity Disorder",
    ]
    lookup = {str(index).casefold(): index for index in frame.index}
    missing = [term for term in terms if term.casefold() not in lookup]
    if missing:
        raise ValueError(f"Published GWAS terms are absent: {missing}.")
    selected = frame.loc[[lookup[term.casefold()] for term in terms]].copy()
    values = -np.log10(selected["Adjusted.P.value"].astype(float))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(np.arange(len(selected)), values, color="#d4deee")
    ax.set(
        yticks=np.arange(len(selected)),
        yticklabels=selected.index,
        xlabel=r"$-\log_{10}(p_{FDR})$",
    )
    ax.invert_yaxis()
    return plots.finish(paths, fig, "supp6_c", selected)


def preservation(paths, panel):
    frame = table(paths, "supp7", "Supplementary Fig 7b,c")
    metric = "Zsummary.qual" if panel == "b" else "Zsummary.pres"
    selected = (frame["Zsummary.qual"] > 10) & (frame["Zsummary.pres"] > 10)
    fig, ax = plt.subplots(figsize=(4, 3))
    for i, (module, row) in enumerate(frame.iterrows()):
        number = int(module.rsplit("M", 1)[1])
        ax.scatter(
            row["Module size"], row[metric], s=40, color=MODULE_COLORS[number - 1]
        )
        ax.annotate(
            module.rsplit("-", 1)[1] + ("*" if selected.loc[module] else ""),
            (row["Module size"], row[metric]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.axhline(10, color=".6", ls="--", lw=0.7)
    ax.set(xlabel="Module size", ylabel=metric)
    return plots.finish(paths, fig, f"supp7_{panel}", frame)


def robustness(paths, panel):
    frame = data.csv(paths, f"derived_validation/supp8_{panel}.csv")
    fig, ax = plt.subplots(
        figsize=(max(7, 0.55 * len(frame.columns)), 0.4 * len(frame) + 1)
    )
    for i, (_, row) in enumerate(frame.iterrows()):
        values = row.to_numpy(float)
        valid = np.isfinite(values)
        finite = values[valid]
        if not len(finite):
            continue
        scale = (
            (finite - finite.min()) / np.ptp(finite)
            if np.ptp(finite)
            else np.ones(len(finite))
        )
        ax.scatter(
            np.flatnonzero(valid),
            np.full(valid.sum(), i),
            s=300,
            c=scale,
            cmap="YlOrRd",
            vmin=0,
            vmax=1,
            linewidths=0.3,
            edgecolors=".7",
        )
        for j in np.flatnonzero(valid):
            ax.text(j, i, f"{values[j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set(
        xticks=np.arange(len(frame.columns)),
        xticklabels=frame.columns,
        yticks=np.arange(len(frame)),
        yticklabels=frame.index,
    )
    ax.invert_yaxis()
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    return plots.finish(paths, fig, f"supp8_{panel}", frame)


def gene_size_curves(paths):
    frame = table(paths, "supp9", "Supplementary Fig9")
    fig, axes = plt.subplots(3, 4, figsize=(11, 7), sharex=True)
    for ax, column in zip(axes.flat, frame):
        ax.plot(
            frame.index.to_numpy(float),
            frame[column],
            "o-",
            color="#616987",
            ms=3,
            lw=1,
        )
        selected = SELECTED_SIZES[column]
        ax.scatter(
            [selected],
            [frame.loc[selected, column]],
            s=100,
            marker="s",
            facecolors="none",
            edgecolors="#bd4a52",
            linewidths=1.2,
        )
        ax.set(
            title=column, xlabel="Input gene-set size", ylabel=r"Cross-validated $R^2$"
        )
    fig.tight_layout()
    return plots.finish(paths, fig, "supp9", frame)
