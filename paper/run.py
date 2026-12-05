#!/usr/bin/env python3
"""Run a figure panel, inspect inputs, or download the published source data."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

# Parallel analyses use the allocated CPUs; nested BLAS pools remain single-threaded.
for variable in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(variable, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from reproduction.config import Paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download-sources")
    commands.add_parser("list")
    commands.add_parser("preflight")
    figures = commands.add_parser("figures")
    figures.add_argument(
        "--figure", nargs="+", help="For example: fig2 ed1 supp9. Default: all."
    )
    figures.add_argument(
        "--panels", nargs="+", help="Panel identifiers from the list command."
    )
    figures.add_argument(
        "--source-only",
        action="store_true",
        help="Use only the published XLSX workbooks.",
    )
    figures.add_argument(
        "--exclude-experiments",
        action="store_true",
        help="Exclude main Fig. 5 and Extended Data Fig. 6.",
    )
    figures.add_argument(
        "--keep-going",
        action="store_true",
        help="Record errors and continue to the next panel.",
    )
    args = parser.parse_args()
    paths = Paths.from_env()
    if args.command == "download-sources":
        from reproduction.sources import download_sources

        print(json.dumps(download_sources(paths), indent=2))
        return 0
    from reproduction.registry import PANELS, SOURCE_ONLY

    if args.command == "list":
        for figure, panels in PANELS.items():
            print(f'{figure}: {", ".join(panels)}')
        return 0
    if args.command == "preflight":
        manifest = json.loads(
            (Path(__file__).parent / "data_manifest.json").read_text()
        )
        missing = []
        for item in manifest["inputs"]:
            try:
                path = paths.input(item["path"])
                print(f'FOUND {item["path"]} ({path.stat().st_size:,} bytes)')
            except FileNotFoundError:
                missing.append(item)
                print(f'MISSING {item["path"]}: {item["source"]}')
        print(
            f"{len(missing)} missing inputs; {paths.n_jobs} available analysis workers."
        )
        return bool(missing)
    from reproduction.style import configure
    import matplotlib.pyplot as plt

    configure()
    selected = args.figure or list(PANELS)
    if args.exclude_experiments:
        selected = [name for name in selected if name not in {"fig5", "ed6"}]
    unknown = set(selected).difference(PANELS)
    if unknown:
        parser.error(f"Unknown figures: {sorted(unknown)}")
    if args.panels and len(selected) != 1:
        parser.error("--panels requires exactly one --figure.")
    report = []
    paths.output.mkdir(parents=True, exist_ok=True)
    for figure in selected:
        panels = args.panels or (
            SOURCE_ONLY.get(figure, []) if args.source_only else PANELS[figure]
        )
        for panel in panels:
            if panel not in PANELS[figure]:
                parser.error(f"Unknown panel {figure}/{panel}.")
            if args.source_only and panel not in SOURCE_ONLY.get(figure, []):
                parser.error(
                    f"{figure}/{panel} also requires the analysis data bundle."
                )
            record = {"figure": figure, "panel": panel}
            started = time.monotonic()
            print(f"Running {figure}/{panel}", flush=True)
            try:
                PANELS[figure][panel](paths)
                record["status"] = "passed"
            except Exception as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")
                traceback.print_exc()
            finally:
                plt.close("all")
                record["seconds"] = round(time.monotonic() - started, 3)
                report.append(record)
                (paths.output / "figure_run.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
            if record["status"] == "failed" and not args.keep_going:
                return 1
    return int(any(record["status"] == "failed" for record in report))


if __name__ == "__main__":
    sys.exit(main())
