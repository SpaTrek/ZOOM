"""Command-line access to regional PLS and single-cell scoring."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time


def _positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"ZOOM {version('zoom')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="Fit PLS gene contributions and optionally score cells"
    )
    for name, help_text in (
        ("expression", "Regional expression CSV: regions × genes"),
        ("sbp", "Phenotype CSV: regions × one phenotype"),
        ("permutations", "Spatial-null CSV: regions × permutations"),
    ):
        run.add_argument(f"--{name}", type=Path, required=True, help=help_text)
    run.add_argument(
        "--output-dir", type=Path, required=True, help="New or empty output directory"
    )
    run.add_argument(
        "--components", type=_positive, required=True, help="Fixed PLS component count"
    )
    run.add_argument("--metric", choices=("VIP", "RC", "PLS1"), default="VIP")
    run.add_argument(
        "--bootstraps",
        type=_positive,
        default=1000,
        help="Bootstrap count for PLS1 only",
    )
    run.add_argument(
        "--prediction-repeats",
        type=int,
        default=0,
        help="CV prediction repeats; 0 skips model-performance testing (default)",
    )
    run.add_argument(
        "--cv", type=_positive, default=10, help="Number of CV folds (default: 10)"
    )
    run.add_argument("--seed", type=int, default=123)
    run.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Workers; -1 uses the available CPU allocation",
    )
    cells = run.add_argument_group("optional single-cell scoring")
    cells.add_argument(
        "--adata", type=Path, help="Single-cell h5ad; reuse layers['gss'] when present"
    )
    cells.add_argument(
        "--ds",
        type=Path,
        help="Gene-indexed CSV with a DS column; optional if stored in h5ad",
    )
    cells.add_argument(
        "--processed",
        action="store_true",
        help="Skip raw-expression QC; compute missing GSS",
    )
    cells.add_argument(
        "--min-genes",
        type=_positive,
        default=250,
        help="Raw QC: minimum genes per cell",
    )
    cells.add_argument(
        "--min-cells", type=_positive, default=50, help="Raw QC: minimum cells per gene"
    )
    cells.add_argument(
        "--neighbors",
        type=_positive,
        default=50,
        help="Neighbors for computing missing GSS",
    )
    cells.add_argument("--gene-size", type=_positive, default=30)
    cells.add_argument(
        "--direction", choices=("positive", "negative"), default="positive"
    )
    cells.add_argument(
        "--gene-bins",
        type=_positive,
        default=20,
        help="GSS bins for control-gene matching",
    )
    cells.add_argument("--fdr-method", choices=("fdr_bh", "group_bh"), default="fdr_bh")
    cells.add_argument("--group", help="Cell annotation column required by group_bh")
    cells.add_argument("--alpha", type=float, default=0.1)
    cells.add_argument(
        "--save-adata",
        action="store_true",
        help="Also save scored.h5ad with reusable GSS",
    )
    return parser


def _read_matrix(path, name):
    import numpy as np
    import pandas as pd

    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if len(header) < 2 or len(set(header)) != len(header):
        raise ValueError(
            f"{name}: provide a CSV header with unique column names and an index column."
        )
    # Preserve spatial identifiers such as '001' and gene symbols such as 'NA'.
    frame = pd.read_csv(path, converters={0: str}, keep_default_na=False)
    # Set the index after parsing: older pandas versions otherwise infer
    # integer indices even when a string converter was explicitly supplied.
    frame = frame.set_index(frame.columns[0])
    frame.index.name = header[0] or None
    if not frame.index.is_unique or frame.index.hasnans or "" in frame.index:
        raise ValueError(f"{name}: row identifiers must be unique and nonempty.")
    if name == "ds":
        if "DS" not in frame:
            raise ValueError("ds: a column named DS is required.")
        frame = frame[["DS"]]
    frame = frame.replace("", np.nan).astype(float)
    if frame.empty:
        raise ValueError(f"{name}: the input matrix is empty.")
    # Core methods check finite values after regional/gene alignment. Missing
    # values outside the retained regions or genes do not enter the analysis.
    return frame


def _check_components(args, n_regions, n_genes):
    n_train = n_regions
    if args.prediction_repeats:
        if not 2 <= args.cv <= n_regions:
            raise ValueError("--cv must be between 2 and the number of regions.")
        n_train -= (n_regions + args.cv - 1) // args.cv
    limit = min(n_genes, n_train - 1)
    if not 1 <= args.components <= limit:
        raise ValueError(
            f"--components must be between 1 and {limit} for these data and CV settings."
        )


def _run(args):
    import anndata as ad
    from joblib import parallel_backend
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from .core import ZOOM, ZOOM_SC
    from .nulls import available_cpus

    started = time.monotonic()
    workers = available_cpus(args.n_jobs)
    if args.prediction_repeats < 0:
        raise ValueError("--prediction-repeats must be nonnegative.")
    if not 0 <= args.seed <= (2**32 - 1) // max(1, args.prediction_repeats):
        raise ValueError(
            "--seed must be nonnegative and remain within uint32 across CV repeats."
        )
    if not 0 < args.alpha < 1:
        raise ValueError("--alpha must be between 0 and 1.")
    if args.neighbors < 2:
        raise ValueError("--neighbors must be at least 2.")
    if not args.adata and (args.ds or args.group or args.save_adata or args.processed):
        raise ValueError("--ds, --group, --save-adata and --processed require --adata.")
    if args.fdr_method == "group_bh" and (not args.adata or not args.group):
        raise ValueError("--fdr-method group_bh requires --adata and --group.")
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            "--output-dir must be a new or empty directory; existing results are preserved."
        )

    expression = _read_matrix(args.expression, "expression")
    sbp = _read_matrix(args.sbp, "sbp")
    permutations = _read_matrix(args.permutations, "permutations")
    inputs = dict(
        expression=expression,
        SBP=sbp,
        SBP_perm=permutations,
        best_comp=args.components,
        cv=args.cv,
        seed=args.seed,
        n_jobs=workers,
    )
    # Validate regional alignment before potentially expensive single-cell preparation.
    regional = ZOOM(**inputs)
    if (
        np.ptp(regional.SBP.to_numpy()) == 0
        or (np.ptp(regional.SBP_perm.to_numpy(), axis=0) == 0).any()
    ):
        raise ValueError(
            "The phenotype and each spatial-null map must vary across retained regions."
        )
    _check_components(args, *expression.shape)
    adata = ad.read_h5ad(args.adata) if args.adata else None
    reused_gss = adata is not None and "gss" in adata.layers
    if adata is not None:
        if not adata.obs_names.is_unique:
            raise ValueError("Cell identifiers must be unique.")
        if args.group and (
            args.group not in adata.obs or adata.obs[args.group].isna().any()
        ):
            raise ValueError(
                "--group must name an annotation column with no missing cell labels."
            )
        common = expression.columns.intersection(adata.var_names)
        _check_components(args, len(expression), len(common))
    ds = _read_matrix(args.ds, "ds") if args.ds else None

    print(
        f"Running ZOOM with {workers} workers and {permutations.shape[1]} spatial-null maps.",
        flush=True,
    )
    # Bound nested BLAS threads while retaining process-level parallelism.
    with parallel_backend("loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        model = regional
        if adata is not None:
            print("Reusing cached GSS." if reused_gss else "Preparing GSS.", flush=True)
            model = ZOOM_SC(
                adata=adata,
                DS=ds,
                processed=args.processed,
                min_genes=args.min_genes,
                min_cells=args.min_cells,
                d=args.neighbors,
                **inputs,
            )
            _check_components(args, *model.expression.shape)
        if args.prediction_repeats:
            print("Evaluating cross-validated model performance.", flush=True)
            model.cv_PLSR(repeats_pred=args.prediction_repeats)
        print("Estimating gene contributions.", flush=True)
        model.get_gene_contrib(metric=args.metric, n_boot=args.bootstraps)
        if adata is not None:
            positive = args.direction == "positive"
            eligible = (
                model.PLS_report.Sign.gt(0) if positive else model.PLS_report.Sign.lt(0)
            )
            if eligible.sum() < args.gene_size:
                raise ValueError(
                    f"Only {eligible.sum()} genes have the requested direction; reduce --gene-size."
                )
            print("Scoring single cells.", flush=True)
            model.get_SBP_score(
                direction=positive,
                gene_size=args.gene_size,
                n_genebin=args.gene_bins,
                fdr_method=args.fdr_method,
                group=args.group,
                alpha=args.alpha,
            )

    output.mkdir(parents=True, exist_ok=True)
    for attribute, filename in (
        ("PLS_report", "gene_contributions.csv"),
        ("weight_perm", "gene_weights_null.csv"),
        ("sign_perm", "gene_signs_null.csv"),
    ):
        getattr(model, attribute).to_csv(output / filename)
    if args.prediction_repeats:
        model.PLS_performance["Predictions"].to_csv(output / "predictions.csv")
        pd.DataFrame({"r": model.PLS_performance["Correlations"]}).to_csv(
            output / "prediction_correlations.csv"
        )
    if adata is not None:
        model.SBP_scores.to_csv(output / "cell_scores.csv")
        if args.save_adata:
            model.adata.write_h5ad(output / "scored.h5ad")
    report = {
        "status": "complete",
        "versions": {
            name: version(name)
            for name in ("zoom", "numpy", "scipy", "pandas", "scikit-learn", "anndata")
        },
        "python": platform.python_version(),
        "arguments": {
            key: str(value.resolve()) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "workers": workers,
        "regions": model.expression.shape[0],
        "genes": model.expression.shape[1],
        "permutations": model.SBP_perm.shape[1],
        "cells": model.adata.n_obs if adata is not None else None,
        "reused_gss": bool(reused_gss),
        "performance": {
            "r": float(model.PLS_r),
            "Q2": float(model.PLS_Q2),
            "p_perm": float(model.PLS_p_perm),
        }
        if args.prediction_repeats
        else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    (output / "run.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(f"Results saved to {output}", flush=True)


def main(argv=None):
    """Return a process exit status for the console and module entry points."""
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"zoom: error: {error}", file=sys.stderr)
        return 1
    return 0
