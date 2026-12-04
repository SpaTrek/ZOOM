#!/usr/bin/env python3
"""Generate fsLR-32k Gaussian random-field null maps.

The script fetches fsLR surfaces with neuromaps, creates white Gaussian noise
on the surface, and applies mesh diffusion to approximate a heat-kernel GRF.
When reference maps are supplied, the number of diffusion steps is calibrated
to match the reference map's edge-wise spatial autocorrelation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
from scipy import sparse


HEMI_ALIASES = {
    "L": "lh",
    "LH": "lh",
    "LEFT": "lh",
    "R": "rh",
    "RH": "rh",
    "RIGHT": "rh",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate biologically meaningless but spatially autocorrelated "
            "Gaussian random-field null maps in fsLR-32k space."
        )
    )
    parser.add_argument("--n-null", type=int, default=100, help="Number of null maps.")
    parser.add_argument("--seed", type=int, default=20260628, help="Random seed.")
    parser.add_argument(
        "--hemi",
        nargs="+",
        default=["L"],
        choices=["L", "R", "LH", "RH", "LEFT", "RIGHT"],
        help="Hemisphere(s) to generate. Default: L.",
    )
    parser.add_argument(
        "--out-dir",
        default="null_maps_fslr32k_grf",
        help="Directory for output .func.gii files.",
    )
    parser.add_argument(
        "--reference-lh",
        nargs="+",
        help=(
            "Optional left-hemisphere .func.gii reference map(s) for "
            "autocorrelation matching. If multiple maps are supplied, null maps "
            "are split as evenly as possible across references."
        ),
    )
    parser.add_argument(
        "--reference-rh",
        nargs="+",
        help=(
            "Optional right-hemisphere .func.gii reference map(s) for "
            "autocorrelation matching. If multiple maps are supplied, null maps "
            "are split as evenly as possible across references."
        ),
    )
    parser.add_argument(
        "--target-edge-corr",
        type=float,
        help=(
            "Target edge-wise autocorrelation if no reference map is supplied. "
            "Example: 0.35. If omitted, --smooth-steps is used directly."
        ),
    )
    parser.add_argument(
        "--smooth-steps",
        type=int,
        default=30,
        help="Diffusion steps used when no target/reference is supplied.",
    )
    parser.add_argument(
        "--max-smooth-steps",
        type=int,
        default=300,
        help="Maximum diffusion steps searched during autocorrelation matching.",
    )
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.5,
        help="Diffusion weight per step. Must be in (0, 1]. Default: 0.5.",
    )
    parser.add_argument(
        "--mask-zero",
        action="store_true",
        help=(
            "Treat zero-valued reference vertices as invalid medial-wall vertices. "
            "Invalid vertices are excluded from calibration and filled with zero."
        ),
    )
    parser.add_argument(
        "--rank-match-reference",
        action="store_true",
        help=(
            "After GRF generation, rank-transform each null map to match the "
            "reference map's marginal distribution. Requires a reference map."
        ),
    )
    parser.add_argument(
        "--separate",
        action="store_true",
        help=(
            "Deprecated compatibility flag. Individual files named "
            "null_1.func.gii ... null_N.func.gii are always written."
        ),
    )
    parser.add_argument(
        "--write-combined",
        action="store_true",
        help="Also write one combined multi-array .func.gii containing all null maps.",
    )
    parser.add_argument(
        "--data-dir",
        help="Optional neuromaps data directory. Defaults to neuromaps' own cache.",
    )
    return parser.parse_args()


def fetch_fslr_surfaces(data_dir: str | None = None) -> dict:
    try:
        from neuromaps.datasets import fetch_fslr
    except ImportError as exc:
        raise SystemExit(
            "This script requires neuromaps. Install it with, for example:\n"
            "  pip install neuromaps\n"
        ) from exc

    kwargs = {"density": "32k"}
    if data_dir:
        kwargs["data_dir"] = data_dir
    surfaces = fetch_fslr(**kwargs)
    if "midthickness" in surfaces:
        return {"lh": surfaces["midthickness"][0], "rh": surfaces["midthickness"][1]}
    if "inflated" in surfaces:
        return {"lh": surfaces["inflated"][0], "rh": surfaces["inflated"][1]}
    raise RuntimeError(
        "Could not find midthickness or inflated surfaces in neuromaps.fetch_fslr output."
    )


def load_surface(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    surf = nib.load(str(path))
    coords = None
    faces = None
    for darray in surf.darrays:
        data = np.asarray(darray.data)
        if data.ndim == 2 and data.shape[1] == 3:
            if np.issubdtype(data.dtype, np.floating):
                coords = data
            else:
                faces = data.astype(np.int64)
    if coords is None or faces is None:
        raise ValueError(f"Could not read coordinates/faces from {path}")
    return coords, faces


def unique_edges(faces: np.ndarray) -> np.ndarray:
    edges = np.vstack(
        (
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        )
    )
    edges.sort(axis=1)
    return np.unique(edges, axis=0)


def adjacency_matrix(
    n_vertices: int, edges: np.ndarray, mask: np.ndarray
) -> sparse.csr_matrix:
    valid_edges = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    row = np.concatenate([valid_edges[:, 0], valid_edges[:, 1]])
    col = np.concatenate([valid_edges[:, 1], valid_edges[:, 0]])
    data = np.ones(row.size, dtype=np.float32)
    adj = sparse.coo_matrix((data, (row, col)), shape=(n_vertices, n_vertices)).tocsr()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv_degree = np.zeros_like(degree, dtype=np.float32)
    nz = degree > 0
    inv_degree[nz] = 1.0 / degree[nz]
    return sparse.diags(inv_degree).dot(adj).tocsr()


def load_reference(
    path: str | None, n_vertices: int, mask_zero: bool
) -> tuple[np.ndarray | None, np.ndarray]:
    if path is None:
        return None, np.ones(n_vertices, dtype=bool)
    data = np.asarray(nib.load(path).darrays[0].data, dtype=np.float64)
    if data.shape[0] != n_vertices:
        raise ValueError(f"{path} has {data.shape[0]} vertices, expected {n_vertices}")
    mask = np.isfinite(data)
    if mask_zero:
        mask &= data != 0
    return data, mask


def split_counts(total: int, n_groups: int) -> list[int]:
    if n_groups < 1:
        raise ValueError("n_groups must be positive.")
    base = total // n_groups
    remainder = total % n_groups
    return [base + int(idx < remainder) for idx in range(n_groups)]


def standardize(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = values.astype(np.float64, copy=True)
    mu = out[mask].mean()
    sigma = out[mask].std(ddof=1)
    if sigma == 0:
        raise ValueError("Cannot standardize a constant map.")
    out[mask] = (out[mask] - mu) / sigma
    out[~mask] = 0.0
    return out


def diffuse(
    values: np.ndarray,
    smoother: sparse.csr_matrix,
    mask: np.ndarray,
    steps: int,
    alpha: float,
) -> np.ndarray:
    out = values.astype(np.float64, copy=True)
    out[~mask] = 0.0
    for _ in range(steps):
        out = (1.0 - alpha) * out + alpha * smoother.dot(out)
        out[~mask] = 0.0
    return standardize(out, mask)


def edge_corr(values: np.ndarray, edges: np.ndarray, mask: np.ndarray) -> float:
    valid_edges = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    x = values[valid_edges[:, 0]]
    y = values[valid_edges[:, 1]]
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]
    y = y[keep]
    if x.size < 3:
        raise ValueError("Too few valid edges for autocorrelation estimation.")
    return float(np.corrcoef(x, y)[0, 1])


def calibrate_steps(
    target: float,
    smoother: sparse.csr_matrix,
    edges: np.ndarray,
    mask: np.ndarray,
    alpha: float,
    max_steps: int,
    rng: np.random.Generator,
    n_probe: int = 8,
) -> tuple[int, float]:
    if not -1 < target < 1:
        raise ValueError("--target-edge-corr must be between -1 and 1.")
    probes = rng.standard_normal((n_probe, mask.size))
    best_step = 0
    best_corr = -np.inf
    best_err = np.inf
    current = probes.copy()
    current[:, ~mask] = 0.0

    for step in range(max_steps + 1):
        corrs = [edge_corr(standardize(row, mask), edges, mask) for row in current]
        mean_corr = float(np.mean(corrs))
        err = abs(mean_corr - target)
        if err < best_err:
            best_step = step
            best_corr = mean_corr
            best_err = err
        if step < max_steps:
            smoothed = smoother.dot(current.T).T
            current = (1.0 - alpha) * current + alpha * smoothed
            current[:, ~mask] = 0.0
    return best_step, best_corr


def rank_match(
    values: np.ndarray, reference: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    out = values.copy()
    ref_sorted = np.sort(reference[mask])
    order = np.argsort(values[mask], kind="mergesort")
    matched = np.empty(order.size, dtype=np.float64)
    matched[order] = ref_sorted
    out[mask] = matched
    return out


def make_gifti(
    maps: Iterable[np.ndarray], intent: int | str = "NIFTI_INTENT_NONE"
) -> nib.GiftiImage:
    image = nib.GiftiImage()
    for values in maps:
        darray = nib.gifti.GiftiDataArray(
            data=np.asarray(values, dtype=np.float32),
            intent=intent,
            datatype="NIFTI_TYPE_FLOAT32",
        )
        image.add_gifti_data_array(darray)
    return image


def reference_intent(paths: list[str] | None) -> int | str:
    if not paths:
        return "NIFTI_INTENT_NONE"
    return nib.load(paths[0]).darrays[0].intent


def generate_for_hemi(
    hemi: str,
    surf_path: str | Path,
    reference_paths: list[str] | None,
    args: argparse.Namespace,
    rng: np.random.Generator,
    out_dir: Path,
) -> None:
    coords, faces = load_surface(surf_path)
    n_vertices = coords.shape[0]
    edges = unique_edges(faces)
    out_dir.mkdir(parents=True, exist_ok=True)
    intent = reference_intent(reference_paths)
    reference_paths = reference_paths or []
    if args.rank_match_reference and not reference_paths:
        raise ValueError("--rank-match-reference requires at least one reference map.")

    if reference_paths:
        counts = split_counts(args.n_null, len(reference_paths))
        reference_specs = list(zip(reference_paths, counts))
    else:
        reference_specs = [(None, args.n_null)]

    all_maps = []
    summary_rows = []
    null_idx = 1

    for ref_idx, (reference_path, n_for_ref) in enumerate(reference_specs, start=1):
        reference, mask = load_reference(reference_path, n_vertices, args.mask_zero)
        smoother = adjacency_matrix(n_vertices, edges, mask)

        if reference is not None:
            target = edge_corr(reference, edges, mask)
            target_source = f"reference {reference_path}"
        elif args.target_edge_corr is not None:
            target = args.target_edge_corr
            target_source = "command line"
        else:
            target = None
            target_source = None

        if target is None:
            steps = args.smooth_steps
            achieved = np.nan
            print(f"{hemi}: reference {ref_idx}: using fixed smooth_steps={steps}")
        else:
            steps, achieved = calibrate_steps(
                target=target,
                smoother=smoother,
                edges=edges,
                mask=mask,
                alpha=args.smooth_alpha,
                max_steps=args.max_smooth_steps,
                rng=rng,
            )
            print(
                f"{hemi}: reference {ref_idx}: target edge corr={target:.4f} "
                f"from {target_source}; using smooth_steps={steps} "
                f"(probe mean={achieved:.4f}); generating n={n_for_ref}"
            )

        edge_corrs = []
        first_null = null_idx
        for _ in range(n_for_ref):
            noise = rng.standard_normal(n_vertices)
            null_map = diffuse(noise, smoother, mask, steps, args.smooth_alpha)
            if args.rank_match_reference:
                null_map = rank_match(null_map, reference, mask)
            null_map[~mask] = 0.0 if args.mask_zero else np.nan
            edge_corrs.append(edge_corr(null_map, edges, mask))

            out_path = out_dir / f"null_{null_idx}.func.gii"
            nib.save(make_gifti([null_map], intent=intent), str(out_path))
            if args.write_combined:
                all_maps.append(null_map)
            null_idx += 1

        target_text = "" if target is None else f"{target:.6f}"
        achieved_text = "" if np.isnan(achieved) else f"{achieved:.6f}"
        summary_rows.append(
            {
                "hemi": hemi,
                "reference_index": ref_idx,
                "reference_path": "" if reference_path is None else reference_path,
                "n_null": n_for_ref,
                "first_null": first_null,
                "last_null": null_idx - 1,
                "smooth_alpha": args.smooth_alpha,
                "smooth_steps": steps,
                "target_edge_corr": target_text,
                "probe_edge_corr": achieved_text,
                "mean_null_edge_corr": f"{np.mean(edge_corrs):.6f}",
                "sd_null_edge_corr": f"{np.std(edge_corrs, ddof=1):.6f}"
                if len(edge_corrs) > 1
                else "",
            }
        )

    summary = out_dir / f"{hemi}.grf_nulls_n{args.n_null}_summary.tsv"
    with summary.open("w", encoding="utf-8") as f:
        columns = [
            "hemi",
            "reference_index",
            "reference_path",
            "n_null",
            "first_null",
            "last_null",
            "smooth_alpha",
            "smooth_steps",
            "target_edge_corr",
            "probe_edge_corr",
            "mean_null_edge_corr",
            "sd_null_edge_corr",
        ]
        f.write("\t".join(columns) + "\n")
        for row in summary_rows:
            f.write("\t".join(str(row[col]) for col in columns) + "\n")

    if args.write_combined:
        combined = out_dir / f"{hemi}.grf_nulls_n{args.n_null}_fsLR32k.func.gii"
        nib.save(make_gifti(all_maps, intent=intent), str(combined))
        print(f"{hemi}: wrote {combined}")

    print(
        f"{hemi}: wrote {args.n_null} individual maps as "
        f"{out_dir / 'null_1.func.gii'} ... {out_dir / f'null_{args.n_null}.func.gii'}"
    )
    print(f"{hemi}: wrote {summary}")


def main() -> None:
    args = parse_args()
    if not 0 < args.smooth_alpha <= 1:
        raise ValueError("--smooth-alpha must be in (0, 1].")
    hemis = [HEMI_ALIASES[h.upper()] for h in args.hemi]
    if len(set(hemis)) != len(hemis):
        raise ValueError("Duplicate hemispheres were requested.")
    refs = {"lh": args.reference_lh, "rh": args.reference_rh}
    surfaces = fetch_fslr_surfaces(args.data_dir)
    rng = np.random.default_rng(args.seed)
    base_out_dir = Path(args.out_dir)

    for hemi in hemis:
        hemi_out_dir = base_out_dir if len(hemis) == 1 else base_out_dir / hemi
        generate_for_hemi(
            hemi=hemi,
            surf_path=surfaces[hemi],
            reference_paths=refs[hemi],
            args=args,
            rng=rng,
            out_dir=hemi_out_dir,
        )


if __name__ == "__main__":
    main()
