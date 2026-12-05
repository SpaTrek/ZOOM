"""Main-figure panels for the version of record."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from . import data, plots
from .sources import table


def atlas(paths):
    frame = data.cells(paths)
    return plots.embedding(
        paths,
        frame,
        ["Supercluster", "Cluster", "Subcluster"],
        "fig2_a",
        categorical=True,
        palette=data.palette(paths, "scRNA_color"),
    )


def null_benchmark(paths, figure="fig2", panel="b"):
    sheet = "Fig 2b" if figure == "fig2" else f"Extended Data Fig 1{panel}"
    return plots.qq(paths, table(paths, figure, sheet), f"{figure}_{panel}")


def simulation_maps(paths, columns=None, name="fig2_c"):
    columns = columns or ["L23IT", "Astro", "L23IT_Astro"]
    frame = data.cell_values(
        paths, "Revision/SBP_simulation/CellTypeMixed.csv", columns
    )
    for column in columns:
        score = frame[column]
        frame[column] = (score - score.min()) / (score.max() - score.min())
    return plots.embedding(paths, frame, columns, name + "_umap", vmin=0, vmax=1)


def simulation_surfaces(paths, figure="fig2"):
    if figure == "fig2":
        frame = table(paths, figure, "Fig 2c", usecols="A:D", nrows=137)
        name = "fig2_c_surface"
    else:
        frame = table(paths, figure, "Extended Data Fig 2c", usecols="A:E", nrows=137)
        name = "ed2_c_surface"
    return plots.parcel_surface(paths, frame, name, cmap="magma")


def simulation_comparison(paths, panel="d"):
    frame = table(paths, "fig2", f"Fig 2{panel}", nrows=7)
    return plots.benchmark(paths, frame, f"fig2_{panel}")


def subcluster_maps(paths):
    metadata = data.cells(paths)
    metadata = metadata.loc[metadata.Cluster == "L3-5 IT"]
    assignment = data.align(data.csv(paths, "source_data/Fig2/L35.csv"), metadata.index)
    metadata = metadata.join(assignment)
    plots.embedding(
        paths, metadata, ["L35_Subcluster"], "fig2_f_groups", categorical=True
    )
    scores = data.align(
        data.csv(paths, "Revision/SBP_simulation/L35_subcluster.csv"), metadata.index
    )
    scores = (scores - scores.min()) / (scores.max() - scores.min())
    return plots.embedding(
        paths,
        metadata.join(scores),
        list(scores),
        "fig2_f_scores",
        vmin=0,
        vmax=1,
        ncols=4,
    )


def receptors(paths, figure="fig2", panel="g"):
    sheet = "Fig 2g" if figure == "fig2" else f"Supplementary Fig 5{panel}"
    return plots.receptor_intervals(
        paths, table(paths, figure, sheet), f"{figure}_{panel}"
    )


def phenotype_heatmap(paths):
    import seaborn as sns
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    frame = table(paths, "fig3", "Fig 3a")
    negative = plt.get_cmap("Greys")(np.linspace(0, 0.6, 128))[:, :3][::-1]
    positive = sns.color_palette("magma_r", 128)
    cmap = LinearSegmentedColormap.from_list(
        "signed_scores", np.vstack([negative, [[1, 1, 1]], positive])
    )
    grid = sns.clustermap(
        frame.T,
        row_cluster=False,
        col_cluster=True,
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=5),
        figsize=(12, 3.5),
        xticklabels=False,
        yticklabels=True,
        dendrogram_ratio=(0.02, 0.2),
        tree_kws={"linewidths": 0.5},
        cbar_pos=None,
    )
    grid.fig.subplots_adjust(bottom=0.18)
    colorbar = grid.fig.add_axes([0.05, 0.055, 0.12, 0.025])
    grid.fig.colorbar(
        grid.ax_heatmap.collections[0],
        cax=colorbar,
        orientation="horizontal",
        ticks=[-2, 0, 5],
        label="95th percentile ZOOM score",
    )
    grid.ax_heatmap.set(xlabel="Subcluster", ylabel="")
    return plots.finish(paths, grid.fig, "fig3_a", frame)


def regional_boxes(paths):
    return plots.summary_boxes(
        paths, table(paths, "fig3", "Fig 3b"), "fig3_b", group="group"
    )


def regional_enrichment(paths):
    frame = table(paths, "fig3", "Fig 3c", header=2)
    means = frame.iloc[:, :10].astype(float)
    pvalues = frame.iloc[:, 11:21].astype(float)
    pvalues.columns = means.columns
    fig, ax = plt.subplots(figsize=(6, 7))
    x, y = np.meshgrid(np.arange(10), np.arange(len(means)))
    significance = -np.log10(pvalues.clip(lower=np.finfo(float).tiny))
    artist = ax.scatter(
        x,
        y,
        c=means.to_numpy(),
        s=20 + np.minimum(significance, 10) * 15,
        cmap="Reds",
        edgecolors=np.where(pvalues.to_numpy().ravel() < 0.05, "black", "none"),
        linewidths=0.4,
    )
    ax.set(
        xticks=np.arange(10),
        xticklabels=means.columns,
        yticks=np.arange(len(means)),
        yticklabels=means.index,
    )
    ax.invert_yaxis()
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    fig.colorbar(artist, ax=ax, label="Mean log fold change", shrink=0.5)
    data.save_table(paths, pvalues, "fig3_c_pvalues")
    return plots.finish(paths, fig, "fig3_c", means)


def phenotype_maps(paths, columns, name):
    frame = data.cell_values(paths, "source_data/SBPs/SBP_scores.csv", columns)
    return plots.embedding(paths, frame, columns, name, vmin=-2, vmax=5)


def oxygen(paths):
    frame = table(paths, "fig3", "Fig 3d", header=2, usecols="E:K", nrows=6)
    ax = plots.heatmap(
        frame, cmap="coolwarm", vmin=-1, vmax=1, label="Pearson correlation"
    )
    plots.finish(paths, ax.figure, "fig3_d_pathway_correlations", frame)
    phenotype_maps(paths, ["oxygen+"], "fig3_d_umap")
    surface = table(paths, "fig3", "Fig 3d", header=2, usecols="A:B", nrows=180)
    return plots.parcel_surface(paths, surface, "fig3_d_surface", cmap="magma")


def myelin(paths):
    phenotype_maps(paths, ["Myelin+", "deltaMT+"], "fig3_e_umap")
    surface = table(paths, "fig3", "Fig 3e & 3f", usecols="A:C", nrows=180)
    return plots.parcel_surface(paths, surface, "fig3_e_surface", cmap="magma")


def pathways(paths, oxygen_only=False):
    scores = data.csv(paths, "source_data/Pathways/UCell_scores.csv")
    columns = list(scores)[:6] if oxygen_only else list(scores)[6:]
    frame = data.cells(paths).join(data.align(scores[columns], data.cells(paths).index))
    return plots.embedding(
        paths,
        frame,
        columns,
        "ed4_d" if oxygen_only else "fig3_f",
        cmap="viridis",
        ncols=3,
    )


def prediction(paths):
    frame = table(paths, "fig4", "Fig 4a", header=2)
    observed = frame[["SBP", "Prediction"]].dropna()
    nulls = frame["perm_score"].dropna().to_numpy(float)
    result = stats.pearsonr(observed.SBP, observed.Prediction)
    fig, (ax, null_ax) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    ax.scatter(
        observed.SBP, observed.Prediction, s=12, color="#446783", rasterized=True
    )
    slope, intercept = np.polyfit(observed.SBP, observed.Prediction, 1)
    limits = np.array([observed.SBP.min(), observed.SBP.max()])
    ax.plot(limits, intercept + slope * limits, color="#b64a5b", lw=1)
    ax.set(
        xlabel="Observed SVG",
        ylabel="Predicted SVG",
        title=f"r = {result.statistic:.2f}",
    )
    null_ax.hist(nulls, bins=30, color="#aaa8bc")
    null_ax.axvline(result.statistic, color="#b64a5b", lw=1.2)
    null_ax.set(xlabel="Prediction correlation", ylabel="Spatial null count")
    data.save_table(
        paths,
        pd.DataFrame(
            {
                "r": [result.statistic],
                "n_regions": [len(observed)],
                "n_permutations": [len(nulls)],
            }
        ),
        "fig4_a_summary",
    )
    return plots.finish(paths, fig, "fig4_a_prediction", frame)


def svg_maps(paths):
    return phenotype_maps(
        paths, ["FG2+", "FG2+_sig", "FG2-", "FG2-_sig"], "fig4_a_umap"
    )


def gene_dotplot(paths, down=False):
    figure, sheet = ("ed5", "Extended Data Fig 5a") if down else ("fig4", "Fig 4b")
    frame = table(paths, figure, sheet, nrows=18).dropna(axis=1, how="all")
    if len(frame) != 16:
        raise ValueError(
            "Expected eight expression means and eight expression fractions."
        )
    means, fractions = frame.iloc[:8].astype(float), frame.iloc[8:16].astype(float)
    return plots.dotplot(paths, means, fractions, "ed5_a" if down else "fig4_b")


def gene_prioritization(paths):
    frame = table(paths, "fig4", "Fig 4c", header=2, index_col=None)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    groups = ["PVALB", "L5/6 IT", "L3–5 IT", "L5/6 IT Car3"]
    for i, (ax, group) in enumerate(zip(axes, groups)):
        part = frame.iloc[:, i * 4 : i * 4 + 3].copy()
        part.columns = ["Gene", "Effect size", "Weight"]
        selected = (part["Effect size"] > 0.1) & (part.Weight > 2)
        ax.scatter(
            part["Effect size"],
            part.Weight,
            s=18,
            c=np.where(selected, "#b25577", ".75"),
        )
        for _, row in part[selected].iterrows():
            ax.annotate(
                row.Gene,
                (row["Effect size"], row.Weight),
                fontsize=6,
                xytext=(2, 2),
                textcoords="offset points",
                fontstyle="italic",
            )
        ax.axvline(0.1, ls="--", color=".7", lw=0.7)
        ax.axhline(2, ls="--", color=".7", lw=0.7)
        ax.set(xlabel="Logistic regression coefficient", title=group)
    axes[0].set_ylabel("PLS VIP")
    return plots.finish(paths, fig, "fig4_c", frame)


def gsea_curves(paths, cell_type="L56 IT Car3"):
    """Reconstruct the running enrichment scores from the archived gene ranking."""
    from .analysis import gsea

    terms = (
        [
            "Cell-Matrix Adhesion (GO:0007160)",
            "Negative Regulation of Wnt Signaling Pathway (GO:0030178)",
        ]
        if cell_type == "L56 IT Car3"
        else ["Guanyl Ribonucleotide Binding (GO:0032561)"]
    )
    result = gsea(paths, cell_type, permutation_num=1000)
    figures = []
    for i, term in enumerate(terms):
        if term not in result.results:
            raise ValueError(f"Missing enrichment term: {term}.")
        values = result.results[term]
        fig, ax = plt.subplots(figsize=(4, 2.5))
        ax.plot(values["RES"], color="#82528a", lw=1)
        ax.axhline(0, color=".7", lw=0.5)
        ax.set(xlabel="Ranked genes", ylabel="Enrichment score", title=term)
        figures.append(
            plots.finish(
                paths,
                fig,
                f'{"fig4_d" if cell_type == "L56 IT Car3" else "ed5_b"}_{i+1}',
                pd.DataFrame({"running_ES": values["RES"]}),
            )
        )
    return figures


def animal_measurements(paths, panel):
    if panel == "a":
        frame = table(paths, "fig5", "Fig 5a", index_col=None, usecols="A:B", nrows=3)
        return plots.animal_points(
            paths,
            frame,
            "fig5_a_quantification",
            "Mean Itga11 puncta per CaMKII+ cell",
            test="ttest",
        )
    labels = {
        "d": "Distance moved (m)",
        "e": "Latency to fall (s)",
        "f": "Change in distance moved (m)",
        "i": "Action potential frequency (Hz)",
    }
    frame = table(paths, "fig5", f"Fig 5{panel}")
    frame.index.name = {
        "d": "Time (min)",
        "e": "Trial",
        "f": "Time (min)",
        "i": "Injected current (pA)",
    }[panel]
    return plots.longitudinal(
        paths,
        frame,
        f"fig5_{panel}",
        labels[panel],
        shade=(4.5, 8.5) if panel == "f" else None,
    )


def supplied_asset(paths, key):
    """Copy an original illustration or experimental image without resampling it."""
    import shutil
    import hashlib
    import json

    path = data.asset(paths, key)
    target = paths.figure(key + path.suffix)
    shutil.copyfile(path, target)
    log = paths.output / "assets_used.json"
    records = json.loads(log.read_text()) if log.exists() else {}
    records[key] = {
        "kind": "original author asset",
        "file": target.name,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    log.write_text(json.dumps(records, indent=2) + "\n")
    print(f"Retained original asset: {key}")
    return target
