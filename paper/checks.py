#!/usr/bin/env python3
"""Compare reconstructed numerical summaries with the published Source Data."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from reproduction.config import Paths
from reproduction import data
from reproduction.sources import table


def comparison(actual, expected, tolerance=1e-6):
    actual = actual.reindex(index=expected.index, columns=expected.columns)
    if actual.isna().any().any() or expected.isna().any().any():
        raise ValueError("Numerical comparison contains missing labels or values.")
    difference = np.abs(actual.to_numpy(float) - expected.to_numpy(float))
    return {
        "shape": list(expected.shape),
        "max_abs_difference": float(difference.max()),
        "tolerance": tolerance,
        "passed": bool((difference <= tolerance).all()),
    }


def check_heatmap(paths):
    from reproduction.analysis import subcluster_quantiles

    scores = data.csv(paths, "source_data/SBPs/SBP_scores.csv")
    actual = subcluster_quantiles(paths, scores)
    expected = table(paths, "fig3", "Fig 3a")
    actual.columns = expected.columns
    return comparison(actual, expected)


def check_simulations(paths):
    from reproduction.benchmarks import simulation_summary

    single, bulk = simulation_summary(paths)
    expected_single = table(paths, "fig2", "Fig 2d", nrows=7)
    expected_bulk = table(paths, "fig2", "Fig 2e", nrows=7).dropna(axis=1, how="all")
    return {
        "single_cell": comparison(single, expected_single),
        "cell_type": comparison(bulk, expected_bulk),
    }


def check_receptors(paths):
    from reproduction.benchmarks import receptor_summary

    summaries = receptor_summary(paths)
    result = {"All": comparison(summaries["All"], table(paths, "fig2", "Fig 2g"))}
    for group, panel in zip(["EX-IT", "EX-NIT", "INH-CGE", "INH-MGE", "NN"], "abcde"):
        result[group] = comparison(
            summaries[group], table(paths, "supp5", f"Supplementary Fig 5{panel}")
        )
    return result


def check_gsea(paths):
    from reproduction.analysis import gsea

    result = {}
    for cell_type, figure, sheet, terms in [
        (
            "L56 IT Car3",
            "fig4",
            "Fig 4d",
            [
                "Cell-Matrix Adhesion (GO:0007160)",
                "Negative Regulation of Wnt Signaling Pathway (GO:0030178)",
            ],
        ),
        (
            "PVALB",
            "ed5",
            "Extended Data Fig 5b",
            ["Guanyl Ribonucleotide Binding (GO:0032561)"],
        ),
    ]:
        expected = table(paths, figure, sheet).loc[
            terms, ["ES", "NES", "NOM p-val", "FDR q-val"]
        ]
        actual = (
            gsea(paths, cell_type).res2d.set_index("Term").loc[terms, expected.columns]
        )
        result[cell_type] = comparison(actual, expected)
    return result


def passed(value):
    if isinstance(value, dict):
        return value.get("passed", all(passed(v) for v in value.values()))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checks",
        nargs="+",
        choices=["heatmap", "simulations", "receptors", "gsea"],
        default=["heatmap", "simulations", "receptors", "gsea"],
    )
    args = parser.parse_args()
    paths = Paths.from_env()
    results = {}
    for name in args.checks:
        start = time.monotonic()
        try:
            result = globals()["check_" + name](paths)
        except Exception as error:
            result = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        results[name] = {"results": result, "seconds": time.monotonic() - start}
        print(name, json.dumps(results[name]), flush=True)
        target = paths.output / "numerical_checks.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2) + "\n")
    sys.exit(0 if passed(results) else 1)
