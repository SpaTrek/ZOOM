"""Reconstruct Supplementary Fig. 8 from the archived validation runs."""
import numpy as np
import pandas as pd
from scipy import stats

from . import data

DESIGNS = {
    "AHBA-robust": [
        "9861_heldout",
        "10021_heldout",
        "12876_heldout",
        "14380_heldout",
        "15496_heldout",
        "15697_heldout",
        "no_mirror",
    ],
    "parcellation": ["Schaefer200", "Schaefer500"],
    "permutation": ["BrainSMASH", "Eigenstrapping", "MSR"],
    "space": ["fsLR.4k"],
}
ROW_ORDER = [
    "MU",
    "KAPPA",
    "HTR1A",
    "HTR4",
    "GABRA5",
    "CNR1",
    "FG1",
    "FG1-",
    "FG2",
    "FG2-",
    "megtheta",
    "oxygen",
    "Myelin",
]


def overlap(base, comparison):
    """Return F1 only when both analyses identify significant cells."""
    first, second = np.asarray(base, bool), np.asarray(comparison, bool)
    if not first.sum() or not second.sum():
        return np.nan
    return 2 * np.count_nonzero(first & second) / (first.sum() + second.sum())


def _read(paths, family, kind, design, negative=False, index=None, columns=None):
    prefix = f"Revision/Validation/{family}/" if family else "Revision/Validation/"
    sign = "neg_" if negative else ""
    # Avoid retaining all large validation matrices in the plotting cache.
    frame = pd.read_csv(
        paths.input(f"{prefix}zoom_{kind}_{sign}{design}.csv"), index_col=0
    )
    if not frame.index.is_unique:
        raise ValueError("Validation matrices must have unique cell identifiers.")
    if index is not None:
        frame = data.align(frame, index)
    if columns is not None:
        frame = frame[columns]
    return frame


def concordance(paths):
    correlations, f1, counts = {}, {}, []
    index = data.cells(paths).index
    for negative, columns in [
        (False, [p for p in ROW_ORDER if not p.endswith("-")]),
        (True, ["FG1", "FG2"]),
    ]:
        baseline = _read(paths, "", "score", "baseline", negative, index, columns)
        baseline_p = _read(paths, "", "padj", "baseline", negative, index, columns)
        for family, designs in DESIGNS.items():
            for design in designs:
                scores = _read(paths, family, "score", design, negative, index, columns)
                pvalues = _read(paths, family, "padj", design, negative, index, columns)
                correlations.setdefault(design, {})
                f1.setdefault(design, {})
                for phenotype in columns:
                    name = phenotype + ("-" if negative else "")
                    correlations[design][name] = baseline[phenotype].corr(
                        scores[phenotype]
                    )
                    first, second = (
                        baseline_p[phenotype] < 0.1,
                        pvalues[phenotype] < 0.1,
                    )
                    f1[design][name] = overlap(first, second)
                    counts.append(
                        {
                            "Design": design,
                            "Phenotype": name,
                            "baseline_significant": int(first.sum()),
                            "validation_significant": int(second.sum()),
                            "intersection": int((first & second).sum()),
                        }
                    )
    a = pd.DataFrame(correlations).reindex(ROW_ORDER)
    b = pd.DataFrame(f1).reindex(
        ["FG1", "FG1-", "FG2-", "megtheta", "oxygen", "Myelin"]
    )
    a.to_csv(paths.result("derived_validation/supp8_a.csv"))
    b.to_csv(paths.result("derived_validation/supp8_b.csv"))
    pd.DataFrame(counts).to_csv(
        paths.result("derived_validation/significant_counts.csv"), index=False
    )
    return a, b


def validation_inputs(paths, family, design, phenotype="FG2"):
    """Use the same atlas and expression data as each original sensitivity run."""
    if family == "AHBA-robust":
        expression = data.csv(
            paths, f"Revision/Validation/{family}/expression_{design}.csv"
        )
        prefix, atlas, null_name = f"HCPMMP/{phenotype}", "HCPMMP", "spin"
    elif family == "parcellation":
        prefix = f"Revision/Validation/{family}/{design}"
        expression = data.csv(paths, f"{prefix}/expression_{design}.csv")
        atlas, null_name = design, "spin"
    else:
        expression = data.csv(paths, "HCPMMP/expression_HCPMMP.csv")
        prefix = f"Revision/Validation/{family}/{design}"
        atlas, null_name = "HCPMMP", design if family == "permutation" else "spin"
    observed = data.csv(paths, f"{prefix}/{phenotype}_{atlas}.csv")
    nulls = data.csv(paths, f"{prefix}/{phenotype}_{null_name}_{atlas}.csv")
    return (
        expression,
        data.align(observed, expression.index),
        data.align(nulls, expression.index),
    )


def key_finding(paths):
    import scanpy as sc
    from sklearn.cross_decomposition import PLSRegression
    from zoom.pls_tool import get_vip2

    reference = sc.read_h5ad(paths.input("dataset_reannot/adult_ctx_gss.h5ad"))
    adata = reference[reference.obs.Class == "L5/6 IT Car3"].copy()
    del reference
    adata.X = adata.layers["gss"]
    baseline = _read(paths, "", "score", "baseline", True, adata.obs_names, ["FG2"]).FG2
    baseline_p = _read(
        paths, "", "padj", "baseline", True, adata.obs_names, ["FG2"]
    ).FG2
    records = {}
    for family, designs in DESIGNS.items():
        for design in designs:
            expression, observed, _ = validation_inputs(paths, family, design)
            model = PLSRegression(n_components=10).fit(
                expression.to_numpy(), observed.to_numpy()
            )
            vip = pd.Series(
                get_vip2(model, expression.to_numpy(), observed.to_numpy()),
                index=expression.columns,
            )
            score = _read(
                paths, family, "score", design, True, adata.obs_names, ["FG2"]
            ).FG2
            pvalue = _read(
                paths, family, "padj", design, True, adata.obs_names, ["FG2"]
            ).FG2
            significant = (pvalue < 0.1) & (score > 2)
            effect = np.nan
            if significant.sum() >= 2 and (~significant).sum() >= 2:
                adata.obs["Significant"] = pd.Categorical(
                    np.where(significant, "Sig", "Others")
                )
                sc.tl.rank_genes_groups(
                    adata,
                    groupby="Significant",
                    groups=["Sig"],
                    reference="Others",
                    method="logreg",
                    max_iter=10000,
                )
                ranking = sc.get.rank_genes_groups_df(adata, group="Sig").set_index(
                    "names"
                )
                effect = ranking.loc["ITGA11", "scores"]
            records[design] = {
                "VIPx": vip.get("ITGA11", np.nan),
                "Corr": baseline.corr(score),
                "F1": overlap(baseline_p < 0.1, pvalue < 0.1),
                "Effect size": effect,
            }
    frame = pd.DataFrame(records)
    frame.to_csv(paths.result("derived_validation/supp8_c.csv"))
    return frame
