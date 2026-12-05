"""Read figure inputs with explicit index alignment."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd


@lru_cache(maxsize=8)
def _csv(path, mtime_ns, size):
    frame = pd.read_csv(path, index_col=0)
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate row identifiers in {path}.")
    return frame


def csv(paths, relative):
    path = paths.input(relative)
    state = path.stat()
    return _csv(str(path), state.st_mtime_ns, state.st_size).copy()


def align(frame, index):
    """Reject missing observations rather than silently changing the sample."""
    missing = index.difference(frame.index)
    if len(missing):
        raise ValueError(
            f"{len(missing)} observations are absent; first: {missing[0]}."
        )
    return frame.reindex(index)


def cells(paths):
    frame = csv(paths, "source_data/sc_dataset/sc_dataset.csv")
    required = ["Supercluster", "Cluster", "Subcluster", "UMAP1", "UMAP2"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"Cell metadata must contain {required}.")
    return frame


def cell_values(paths, relative, columns, subset=None):
    metadata = cells(paths)
    if subset is not None:
        metadata = metadata.loc[subset(metadata)]
    values = align(csv(paths, relative), metadata.index)
    return metadata.join(values.loc[:, columns])


def gene_values(paths, genes, layer=None, subset=None):
    """Read selected genes without loading the full expression matrix."""
    import anndata as ad
    import h5py
    from scipy import sparse

    metadata = cells(paths)
    if subset is not None:
        metadata = metadata.loc[subset(metadata)]
    # The on-disk sparse reader supports both CSR and CSC encodings.
    from anndata._io.specs import read_elem

    with h5py.File(paths.input("dataset_reannot/adult_ctx_gss.h5ad"), "r") as handle:
        obs = read_elem(handle["obs"])
        var = read_elem(handle["var"])
        rows = obs.index.get_indexer(metadata.index)
        cols = var.index.get_indexer(genes)
        if (rows < 0).any() or (cols < 0).any():
            raise ValueError("Requested cells or genes are absent from the reference.")
        key = "X" if layer is None else f"layers/{layer}"
        node = handle[key]
        if isinstance(node, h5py.Group):
            factory = getattr(ad, "io", None)
            if factory is not None and hasattr(factory, "sparse_dataset"):
                matrix = factory.sparse_dataset(node)
            else:
                from anndata.experimental import sparse_dataset

                matrix = sparse_dataset(node)
            values = matrix[:, cols][rows]
        else:
            # h5py requires increasing column indices.
            order = np.argsort(cols)
            values = node[:, cols[order]][rows][:, np.argsort(order)]
        values = values.toarray() if sparse.issparse(values) else np.asarray(values)
    return metadata.join(pd.DataFrame(values, index=metadata.index, columns=genes))


def palette(paths, category="method_color"):
    """Use the mean RGB values of the original single-color swatches."""
    from PIL import Image

    folder = paths.data / "Visualization" / "color" / category
    if not folder.is_dir():
        return {}
    colors = {}
    for path in sorted(folder.glob("*.jpg")):
        with Image.open(path) as image:
            colors[path.stem] = tuple(
                np.asarray(image.convert("RGB")).mean(axis=(0, 1)) / 255
            )
    return colors


def save_table(paths, frame, name):
    target = paths.output / "tables" / f"{name}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target)
    return target


def asset(paths, key):
    """Resolve author-supplied microscopy, trace, or illustration assets."""
    manifest = paths.input("figure_assets/assets.json")
    specification = json.loads(manifest.read_text())
    if key not in specification:
        raise FileNotFoundError(f"Asset {key!r} is not listed in {manifest}.")
    return paths.input(specification[key])
