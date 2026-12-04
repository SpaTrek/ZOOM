"""Shared plotting primitives for the published figure panels."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy import stats

from . import data
from .style import METHOD_COLORS as COLORS, save

RECEPTORS = ["OPRM1", "OPRK1", "HTR1A", "HTR4", "GABRA5", "CNR1"]
METHODS = ["Seurat", "VISION", "VAM", "UCell", "scDRS", "ZOOM"]


def finish(paths, fig, name, frame=None):
    if frame is not None:
        data.save_table(paths, frame, name)
    save(fig, paths, name)
    return fig


def heatmap(
    frame,
    ax=None,
    cmap="rocket_r",
    vmin=None,
    vmax=None,
    label=None,
    stars=None,
    figsize=None,
):
    import seaborn as sns

    if ax is None:
        _, ax = plt.subplots(
            figsize=figsize
            or (max(3, 0.45 * frame.shape[1]), max(2, 0.18 * frame.shape[0]))
        )
    sns.heatmap(
        frame.astype(float),
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": label or ""},
        xticklabels=True,
        yticklabels=True,
    )
    ax.tick_params(length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    if stars is not None:
        p = stars.reindex(index=frame.index, columns=frame.columns)
        for i, j in np.argwhere(p.to_numpy(dtype=float) < 0.05):
            ax.text(
                j + 0.5,
                i + 0.5,
                "*",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if frame.iloc[i, j] > 0.55 else "black",
            )
    return ax


def qq(paths, frame, name):
    colors = {**COLORS, **data.palette(paths)}
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    for method, group in frame.groupby("Method", sort=False):
        group = group.sort_values("Quantile")
        # The source workbook already stores -log10(p), including its intervals.
        x = group["Quantile"].to_numpy(float)
        y = group["mean"].to_numpy(float)
        lo = group["ci_lower"].to_numpy(float)
        hi = group["ci_upper"].to_numpy(float)
        ax.plot(x, y, label=method, lw=1, color=colors.get(method))
        ax.fill_between(
            x, lo, hi, color=ax.lines[-1].get_color(), alpha=0.13, linewidth=0
        )
    limit = float(frame["Quantile"].max())
    ax.plot([0, limit], [0, limit], "--", color=".65", lw=0.8)
    ax.set(xlabel=r"Expected $-\log_{10}(p)$", ylabel=r"Observed $-\log_{10}(p)$")
    ax.legend(frameon=False, fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
    return finish(paths, fig, name, frame)


def benchmark(paths, frame, name):
    colors = {**COLORS, **data.palette(paths)}
    frame = frame.dropna(axis=1, how="all").apply(pd.to_numeric)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    markers = dict(zip(METHODS, ["o", "^", "v", "D", "s", "*"]))
    markers.update({"Bulk-deconvolution": "P", "GSEA": "X"})
    for method in frame.columns:
        ax.scatter(
            np.arange(len(frame)),
            frame[method],
            s=26,
            marker=markers[method],
            color=colors.get(method),
            label=method,
        )
    ax.set(
        xticks=np.arange(len(frame)),
        xticklabels=frame.index,
        ylabel="Target margin score",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    return finish(paths, fig, name, frame)


def receptor_intervals(paths, frame, name):
    colors = {**COLORS, **data.palette(paths)}
    frame = frame.copy()
    labels = frame.index.to_series().str.rsplit("_", n=1, expand=True)
    frame["Method"], frame["Gene"] = labels[0], labels[1]
    fig, ax = plt.subplots(figsize=(7, 3.3))
    for i, method in enumerate(METHODS):
        group = frame[frame.Method == method].set_index("Gene").reindex(RECEPTORS)
        mean = group["Mean"].to_numpy(float)
        interval = np.vstack(
            [mean - group.Lower.to_numpy(float), group.Upper.to_numpy(float) - mean]
        )
        ax.errorbar(
            np.arange(6) + (i - 2.5) * 0.12,
            mean,
            yerr=interval,
            fmt="o",
            ms=3,
            capsize=2,
            lw=0.8,
            color=colors.get(method),
            label=method,
        )
    ax.set(xticks=np.arange(6), xticklabels=RECEPTORS, ylabel="Pearson correlation")
    ax.axhline(0, lw=0.5, color=".7")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    return finish(paths, fig, name, frame)


def embedding(
    paths,
    frame,
    columns,
    name,
    categorical=False,
    cmap="magma_r",
    vmin=None,
    vmax=None,
    titles=None,
    ncols=3,
    palette=None,
    size=0.25,
):
    ncols = min(ncols, len(columns))
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.8 * ncols, 2.6 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    xy = frame[["UMAP1", "UMAP2"]].to_numpy(float)
    if not np.isfinite(xy).all():
        raise ValueError("UMAP coordinates contain missing or non-finite values.")
    for ax, column, title in zip(axes.flat, columns, titles or columns):
        values = frame[column]
        if categorical:
            categories = list(pd.Categorical(values).categories)
            colors = palette or {}
            fallback = plt.get_cmap("tab20")
            for i, category in enumerate(categories):
                mask = (values == category).to_numpy()
                ax.scatter(
                    *xy[mask].T,
                    s=size,
                    color=colors.get(category, fallback(i % 20)),
                    label=category,
                    linewidths=0,
                    rasterized=True,
                )
            if len(categories) <= 25:
                ax.legend(
                    frameon=False,
                    fontsize=5,
                    markerscale=5,
                    loc="upper left",
                    bbox_to_anchor=(1, 1),
                )
        else:
            values = values.to_numpy(float)
            valid = np.isfinite(values)
            ax.scatter(*xy.T, s=size, color=".87", linewidths=0, rasterized=True)
            order = np.flatnonzero(valid)[np.argsort(values[valid], kind="stable")]
            artist = ax.scatter(
                *xy[order].T,
                c=values[order],
                s=size,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                linewidths=0,
                rasterized=True,
            )
            fig.colorbar(artist, ax=ax, orientation="horizontal", pad=0.02, shrink=0.7)
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal")
        ax.axis("off")
    for ax in list(axes.flat)[len(columns) :]:
        ax.axis("off")
    return finish(paths, fig, name)


def summary_boxes(paths, frame, name, group=None, ylabel="Normalized SBP"):
    groups = list(frame[group].unique()) if group else [None]
    fig, axes = plt.subplots(
        1, len(groups), figsize=(3.5 * len(groups), 3), squeeze=False
    )
    for ax, key in zip(axes.flat, groups):
        part = frame if key is None else frame.loc[frame[group] == key]
        boxes = [
            dict(
                label=str(index),
                med=row["median"],
                q1=row["Q1"],
                q3=row["Q3"],
                whislo=row["lower_whisker"],
                whishi=row["upper_whisker"],
                fliers=[],
            )
            for index, row in part.iterrows()
        ]
        ax.bxp(
            boxes,
            showfliers=False,
            widths=0.65,
            medianprops={"color": "#44576b"},
            boxprops={"color": ".45"},
        )
        ax.set(ylabel=ylabel, title=str(key or ""))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return finish(paths, fig, name, frame)


def dotplot(paths, means, fractions, name):
    fractions = fractions.reindex(index=means.index, columns=means.columns)
    if fractions.isna().any().any():
        raise ValueError("Expression means and fractions are not aligned.")
    # Scale each gene across groups, matching scanpy standard_scale="var".
    scaled = (
        means.sub(means.min())
        .div((means.max() - means.min()).replace(0, np.nan))
        .fillna(0)
    )
    fig, ax = plt.subplots(
        figsize=(max(5, 0.35 * len(means.columns)), max(2, 0.3 * len(means)))
    )
    x, y = np.meshgrid(np.arange(len(means.columns)), np.arange(len(means)))
    artist = ax.scatter(
        x.ravel(),
        y.ravel(),
        c=scaled.to_numpy().ravel(),
        s=fractions.to_numpy().ravel() * 120,
        cmap="Reds",
        vmin=0,
        vmax=1,
    )
    ax.set(
        xticks=np.arange(len(means.columns)),
        xticklabels=means.columns,
        yticks=np.arange(len(means)),
        yticklabels=means.index,
    )
    ax.invert_yaxis()
    plt.setp(ax.get_xticklabels(), rotation=90, fontstyle="italic")
    fig.colorbar(artist, ax=ax, label="Scaled mean expression", shrink=0.6)
    for fraction in [0.25, 0.5, 1]:
        ax.scatter([], [], s=fraction * 120, color=".6", label=f"{fraction:.0%}")
    ax.legend(
        title="Fraction", frameon=False, bbox_to_anchor=(1.25, 0.5), loc="center left"
    )
    data.save_table(paths, fractions, name + "_fractions")
    return finish(paths, fig, name, means)


def longitudinal(paths, frame, name, ylabel, shade=None):
    # pandas suffixes repeated blank headers; only the first subject column has a group label.
    starts = [
        i for i, c in enumerate(frame.columns) if not str(c).startswith("Unnamed:")
    ]
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    if shade is not None:
        ax.axvspan(*shade, color="gold", alpha=0.1, linewidth=0)
        ax.text(
            np.mean(shade),
            0.96,
            "Light",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
        )
    summaries = []
    group_colors = ["#cb6d6b", "#7196b8", "#777777"]
    for i, start in enumerate(starts):
        stop = starts[i + 1] if i + 1 < len(starts) else len(frame.columns)
        block = frame.iloc[:, start:stop].apply(pd.to_numeric).dropna(axis=1, how="all")
        count = block.count(axis=1)
        mean, sem = block.mean(axis=1), block.std(axis=1, ddof=1) / np.sqrt(count)
        label = str(frame.columns[start]).strip()
        ax.errorbar(
            frame.index.to_numpy(float),
            mean,
            yerr=sem,
            fmt="o-",
            lw=1,
            ms=3,
            capsize=2,
            label=label,
            color=group_colors[i % 3],
        )
        summaries.append(
            pd.DataFrame({"group": label, "mean": mean, "sem": sem, "n": count})
        )
    ax.set(xlabel=str(frame.index.name), ylabel=ylabel)
    ax.legend(frameon=False, fontsize=7)
    return finish(paths, fig, name, pd.concat(summaries))


def animal_points(paths, frame, name, ylabel, test="mannwhitney"):
    frame = frame.iloc[:, :2].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    values = [frame[column].dropna().to_numpy(float) for column in frame]
    result = (
        stats.ttest_ind(*values, equal_var=True)
        if test == "ttest"
        else stats.mannwhitneyu(*values, alternative="two-sided", method="exact")
    )
    fig, ax = plt.subplots(figsize=(2.8, 3))
    for i, value in enumerate(values):
        # Fixed offsets reveal all animals without introducing stochastic jitter.
        offsets = np.linspace(-0.1, 0.1, len(value))
        ax.scatter(i + offsets, value, s=22, color=["#777777", "#cb6d6b"][i])
        ax.errorbar(
            i, value.mean(), yerr=stats.sem(value), color="black", capsize=4, fmt="_"
        )
    ax.set(
        xticks=[0, 1],
        xticklabels=frame.columns,
        ylabel=ylabel,
        title=f"Two-sided p = {result.pvalue:.4g}",
    )
    data.save_table(
        paths,
        pd.DataFrame(
            [
                {
                    "test": test,
                    "statistic": result.statistic,
                    "p": result.pvalue,
                    "n1": len(values[0]),
                    "n2": len(values[1]),
                }
            ]
        ),
        name + "_test",
    )
    return finish(paths, fig, name, frame)


def parcel_surface(paths, frame, name, cmap="viridis", vmin=None, vmax=None):
    """Project parcel values onto the left fsLR-32k inflated surface."""
    import nibabel as nib
    from nilearn import plotting, surface

    label = np.asarray(
        nib.load(paths.input("HCPMMP/lh.HCPMMP1.fsLR.32k.label.gii")).agg_data()
    )
    mesh_path = paths.input("surfaces/fsLR.32k.L.inflated.surf.gii")
    mesh = surface.load_surf_mesh(str(mesh_path))
    if len(label) != len(mesh.coordinates):
        raise ValueError("Parcellation and surface vertex counts differ.")
    frame = frame.copy()
    frame.index = pd.to_numeric(frame.index)
    fig = plt.figure(figsize=(6, 2.1 * len(frame.columns)))
    for i, column in enumerate(frame):
        values = pd.Series(label).map(frame[column]).to_numpy(float)
        for j, view in enumerate(["lateral", "medial"]):
            ax = fig.add_subplot(len(frame.columns), 2, i * 2 + j + 1, projection="3d")
            plotting.plot_surf_stat_map(
                mesh,
                values,
                hemi="left",
                view=view,
                axes=ax,
                figure=fig,
                cmap=cmap,
                colorbar=(j == 1),
                symmetric_cbar=False,
                vmin=vmin,
                vmax=vmax,
                title=str(column) if j == 0 else None,
            )
    return finish(paths, fig, name, frame)
