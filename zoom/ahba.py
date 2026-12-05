"""Configurable AHBA preparation with donor-aware stability filtering."""
from contextlib import contextmanager
from numbers import Integral
from threading import RLock

import abagen
from abagen.correct import keep_stable_genes
from abagen.datasets import check_donors
import numpy as np
import pandas as pd

from .nulls import available_cpus


_ABAGEN_LOCK = RLock()


@contextmanager
def _sample_filter(hemisphere, structures):
    """Apply the anatomical restriction before probe selection and restore it."""
    with _ABAGEN_LOCK:
        original = abagen.samples_.drop_mismatch_samples

        def filtered(annotation, ontology):
            frame = original(annotation, ontology)
            if structures is not None:
                frame = frame.loc[frame.structure.isin(structures)]
            if hemisphere is not None:
                frame = frame.loc[frame.hemisphere == hemisphere]
            return frame.copy()

        abagen.samples_.drop_mismatch_samples = filtered
        try:
            yield
        finally:
            abagen.samples_.drop_mismatch_samples = original


def abagen_ctx(
    atlas,
    atlas_info,
    data_dir,
    donors_threshold=3,
    gene_stability_threshold=0.5,
    *,
    donors="all",
    exclude_donors=None,
    lr_mirror="rightleft",
    hemisphere="L",
    structures=("cortex",),
    stability_percentile=True,
    stability_rank=True,
    n_proc=6,
    return_details=False,
    **abagen_kwargs,
):
    """Prepare AHBA expression using configurable abagen preprocessing.

    Existing calls retain the published left-cortical, right-to-left mirrored
    workflow, a three-donor coverage threshold and the top half of genes by
    differential stability. Filtering occurs before probe selection.

    Parameters
    ----------
    atlas, atlas_info, data_dir
        Atlas, metadata and microarray cache accepted by abagen. Any compatible
        parcellation may be supplied, including donor-specific native atlases.
    donors_threshold : int
        Minimum number of sampled donors per retained region.
    gene_stability_threshold : float or None
        Percentile fraction (0.5 retains the top half) when
        ``stability_percentile=True``; an absolute correlation cutoff otherwise.
        None disables gene filtering. Stability is still estimated when at least
        two donors are present; a single donor has undefined (NaN) stability.
    donors : str or sequence
        AHBA donor IDs, or 'all'.
    exclude_donors : sequence, optional
        Donors removed before the entire abagen pipeline, including probe
        selection. This implements strict leave-one-donor-out processing.
    lr_mirror : str or None
        abagen mirroring option. None disables mirroring.
    hemisphere : {'L', 'R', 'B', 'both', None}
        Tissue hemisphere retained after optional mirroring. 'both' and None
        impose no hemisphere restriction.
    structures : str, sequence or None
        Tissue classes retained before probe selection; None retains all classes.
    stability_percentile, stability_rank : bool
        Interpret the threshold as a percentile and use Spearman correlations,
        respectively. False selects an absolute threshold or Pearson correlation.
    n_proc : int
        abagen download worker limit; capped by the CPU allocation. abagen's
        numerical preprocessing remains serial.
    return_details : bool
        Also return donor matrices, sample counts, abagen report and settings.
    **abagen_kwargs
        Additional abagen options, including probe_selection, donor_probes,
        ibf_threshold, sample_norm, gene_norm, missing, tolerance, norm_matched,
        norm_structures, corrected_mni, reannotated, agg_metric and verbose.
        Donor-level aggregation is required to estimate stability. Other fully
        processed expression matrices can be passed directly to ZOOM.

    Returns
    -------
    expression, stability : DataFrame
        Regional expression and differential stability (column 'DS').
    details : dict, optional
        Returned only when return_details=True. The abagen report describes its
        own operations; details['settings'] additionally records ZOOM filters.
    """
    if hemisphere == "both":
        hemisphere = None
    if hemisphere not in (None, "L", "R", "B"):
        raise ValueError("hemisphere must be L, R, B, both or None.")
    if isinstance(structures, str):
        structures = (structures,)
    if structures is not None:
        structures = tuple(structures)
        valid = {"cortex", "subcortex/brainstem", "cerebellum", "white matter", "other"}
        if not structures or set(structures).difference(valid):
            raise ValueError(f"structures must be drawn from {sorted(valid)}, or None.")
    selected = check_donors(donors)
    if exclude_donors is not None:
        excluded = check_donors(exclude_donors)
        if not set(excluded).issubset(selected):
            raise ValueError("exclude_donors contains donors not selected by donors.")
        selected = [donor for donor in selected if donor not in excluded]
    if not selected:
        raise ValueError("At least one donor must remain.")
    if (
        not isinstance(donors_threshold, Integral)
        or isinstance(donors_threshold, bool)
        or not 1 <= donors_threshold <= len(selected)
    ):
        raise ValueError(
            "donors_threshold must be between 1 and the number of selected donors."
        )
    if gene_stability_threshold is not None:
        low = 0 if stability_percentile else -1
        if (
            not np.isfinite(gene_stability_threshold)
            or not low <= gene_stability_threshold <= 1
        ):
            raise ValueError(
                "Stability threshold is outside its percentile/correlation range."
            )
        if len(selected) < 2:
            raise ValueError(
                "Stability filtering requires at least two donors; use gene_stability_threshold=None for one donor."
            )
    reserved = set(abagen_kwargs).intersection(
        {"return_donors", "return_counts", "return_report"}
    )
    if reserved:
        raise ValueError(
            f"Use return_details=True instead of overriding {sorted(reserved)}."
        )
    if abagen_kwargs.get("region_agg", "donors") != "donors":
        raise ValueError(
            "abagen_ctx requires region_agg='donors' for stability estimation. Pass other preprocessed expression matrices directly to ZOOM."
        )
    options = dict(abagen_kwargs)
    options.setdefault("verbose", 1)
    workers = available_cpus(n_proc)
    with _sample_filter(hemisphere, structures):
        donor_expression, counts, report = abagen.get_expression_data(
            atlas=atlas,
            atlas_info=atlas_info,
            data_dir=data_dir,
            donors=selected,
            lr_mirror=lr_mirror,
            n_proc=workers,
            return_donors=True,
            return_counts=True,
            return_report=True,
            **options,
        )
    if not isinstance(donor_expression, dict):
        raise TypeError("abagen must return a donor-ID-to-DataFrame mapping.")
    donor_expression = {str(key): frame for key, frame in donor_expression.items()}
    if set(donor_expression) != set(selected):
        raise ValueError("abagen returned an unexpected set of donors.")
    counts = counts.copy()
    counts.columns = counts.columns.astype(str)
    counts = counts.loc[:, selected]
    retained = counts.index[(counts > 0).sum(axis=1) >= donors_threshold]
    if len(retained) < 2:
        raise ValueError("Fewer than two regions passed the donor coverage threshold.")
    expression = [donor_expression[donor].loc[retained] for donor in selected]
    genes = expression[0].columns
    if any(not frame.columns.equals(genes) for frame in expression):
        raise ValueError("Donor gene columns must be identical and in the same order.")
    if len(selected) >= 2:
        filtered, values = keep_stable_genes(
            expression,
            threshold=gene_stability_threshold
            if gene_stability_threshold is not None
            else -1,
            percentile=stability_percentile
            if gene_stability_threshold is not None
            else False,
            rank=stability_rank,
            return_stability=True,
        )
        if gene_stability_threshold is not None:
            expression = filtered
    else:
        values = np.full(len(genes), np.nan)
    stability = pd.DataFrame({"DS": values}, index=genes)
    metric = options.get("agg_metric", "mean")
    expression = pd.concat(expression).groupby(level=0).aggregate(metric)
    expression.index.name = "label"
    if expression.empty:
        raise ValueError("No genes passed stability filtering.")
    settings = {
        "donors": selected,
        "donors_threshold": int(donors_threshold),
        "lr_mirror": lr_mirror,
        "hemisphere": hemisphere,
        "structures": structures,
        "gene_stability_threshold": gene_stability_threshold,
        "stability_percentile": stability_percentile,
        "stability_rank": stability_rank,
        "n_proc": workers,
        "abagen_kwargs": options,
    }
    if return_details:
        return (
            expression,
            stability,
            {
                "donor_expression": donor_expression,
                "counts": counts,
                "report": report,
                "settings": settings,
            },
        )
    return expression, stability
