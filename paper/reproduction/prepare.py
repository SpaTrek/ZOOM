"""Prepare portable plotting inputs without modifying the downloaded data."""
import shutil
from . import data


def receptor_expression(paths):
    """Read RNA and GSS independently; the historical CSV duplicated the RNA columns."""
    genes = ["OPRM1", "OPRK1", "HTR1A", "HTR4", "GABRA5", "CNR1"]
    rna = data.gene_values(paths, genes)[genes].add_suffix("_X")
    gss = data.gene_values(paths, genes, layer="gss")[genes].add_suffix("_gss")
    result = rna.join(gss)
    result.to_csv(paths.result("source_data/Suppl/receptor_expression.csv"))
    return result


def export_gss_for_r(paths):
    """Export the complete GSS matrix with explicit cell and gene identifiers."""
    import scanpy as sc
    import pandas as pd
    from scipy.io import mmwrite

    reference = sc.read_h5ad(paths.input("dataset_reannot/adult_ctx_gss.h5ad"))
    target = paths.result("derived_reference/gss.mtx")
    mmwrite(target, reference.layers["gss"])
    pd.DataFrame(index=reference.obs_names).to_csv(
        paths.result("derived_reference/gss_cells.csv")
    )
    pd.DataFrame(index=reference.var_names).to_csv(
        paths.result("derived_reference/gss_genes.csv")
    )
    return target


def gss(paths):
    """Reuse the reference GSS layer, or calculate it once from normalized RNA."""
    import h5py

    try:
        existing = paths.input("dataset_reannot/adult_ctx_gss.h5ad")
        with h5py.File(existing, "r") as handle:
            if "gss" in handle["layers"]:
                return existing
        source = existing
    except FileNotFoundError:
        source = paths.input("dataset_reannot/adult_ctx_reannot.h5ad")
    import scanpy as sc
    from zoom import ZOOM_SC
    from .analysis import inputs

    adata = sc.read_h5ad(source)
    expression, observed, nulls = inputs(paths, "FG2")
    model = ZOOM_SC(
        adata,
        expression,
        observed,
        nulls,
        best_comp=14,
        processed=True,
        DS=paths.input("HCPMMP/DS_HCPMMP.csv"),
        n_jobs=paths.n_jobs,
    )
    # Preserve normalized RNA in X for the comparator methods and gene-expression panels.
    model.adata.X = adata[:, model.adata.var_names].X.copy()
    target = paths.result("dataset_reannot/adult_ctx_gss.h5ad")
    model.adata.write_h5ad(target)
    return target


def surfaces(paths):
    from neuromaps.datasets import fetch_atlas

    atlas = fetch_atlas("fsLR", "32k")
    source = atlas["inflated"][0]
    target = paths.result("surfaces/fsLR.32k.L.inflated.surf.gii")
    shutil.copyfile(source, target)
    return target


def animal_long_tables(paths):
    """Retain each subject's repeated measurements for the ANOVA scripts."""
    import pandas as pd
    from .sources import table

    outputs = {}
    for panel in "defi":
        frame = table(paths, "fig5", f"Fig 5{panel}")
        starts = [
            i
            for i, column in enumerate(frame)
            if not str(column).startswith("Unnamed:")
        ]
        rows = []
        for i, start in enumerate(starts):
            stop = starts[i + 1] if i + 1 < len(starts) else len(frame.columns)
            group = str(frame.columns[start]).strip()
            for subject, column in enumerate(frame.columns[start:stop], 1):
                for time, value in frame[column].items():
                    if pd.notna(value):
                        rows.append(
                            {
                                "subject": f"{group}_{subject}",
                                "group": group,
                                "time": time,
                                "value": value,
                            }
                        )
        result = pd.DataFrame(rows)
        result.to_csv(paths.result(f"animal/fig5_{panel}_long.csv"), index=False)
        outputs[panel] = result
    return outputs
