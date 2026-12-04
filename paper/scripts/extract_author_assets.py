#!/usr/bin/env python3
"""Extract unchanged illustrative panels from the authors' final figure PDFs."""
import argparse
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

# Coordinates are fractions of the visible page, measured from its top-left corner.
PANELS = {
    "fig1": ("Figs/Fig1.pdf", (0, 0, 1, 1)),
    "fig5_a_images": ("Figs/Fig5_corrected.pdf", (0, 0, 0.27, 0.273)),
    "fig5_b": ("Figs/Fig5_corrected.pdf", (0.444, 0, 0.581, 0.273)),
    "fig5_c": ("Figs/Fig5_corrected.pdf", (0.596, 0, 1, 0.273)),
    "fig5_g": ("Figs/Fig5_corrected.pdf", (0, 0.635, 0.247, 1)),
    "fig5_h": ("Figs/Fig5_corrected.pdf", (0.250, 0.635, 0.558, 1)),
    "ed1_a": (
        "Extended Data Figs/Extended Data Fig PDFs/Extended Data Fig1.pdf",
        (0, 0.015, 1, 0.275),
    ),
    "ed2_a": (
        "Extended Data Figs/Extended Data Fig PDFs/Extended Data Fig2.pdf",
        (0, 0.024, 1, 0.175),
    ),
    "ed6_b": (
        "Extended Data Figs/Extended Data Fig PDFs/Extended Data Fig6.pdf",
        (0.520, 0.265, 0.835, 0.476),
    ),
    "ed6_d": (
        "Extended Data Figs/Extended Data Fig PDFs/Extended Data Fig6.pdf",
        (0, 0.492, 0.312, 0.703),
    ),
    "ed6_f": (
        "Extended Data Figs/Extended Data Fig PDFs/Extended Data Fig6.pdf",
        (0.520, 0.492, 0.835, 0.703),
    ),
    "ed6_a_mouse": (
        "Extended Data Figs/Extended Data Fig PDFs/Extended Data Fig6.pdf",
        (0, 0.265, 0.323, 0.476),
    ),
}


def extract(source_root, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest, provenance = {}, []
    for key, (relative, crop) in PANELS.items():
        source = source_root / relative
        page = PdfReader(source).pages[0]
        if page.rotation:
            raise ValueError(f"Unexpected page rotation in {relative}.")
        left, bottom, right, top = map(float, page.cropbox)
        width, height = right - left, top - bottom
        x0, y0, x1, y1 = crop
        page.cropbox = RectangleObject(
            (left + x0 * width, top - y1 * height, left + x1 * width, top - y0 * height)
        )
        page.mediabox = page.cropbox
        writer = PdfWriter()
        writer.add_page(
            page, excluded_keys=["/Metadata", "/PieceInfo", "/LastModified"]
        )
        target = output / f"{key}.pdf"
        with target.open("wb") as handle:
            writer.write(handle)
        manifest[key] = f"figure_assets/{target.name}"
        provenance.append(
            {
                "panel": key,
                "source": relative,
                "crop": crop,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "asset_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "kind": "unchanged author figure asset",
            }
        )
    (output / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    extract(arguments.source_root, arguments.output)
