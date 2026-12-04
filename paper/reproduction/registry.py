"""Explicit panel entry points; no notebook depends on a previous kernel."""
from functools import partial

from . import figure_main as main
from . import figure_extended as extended
from . import figure_supplementary as supplementary


PANELS = {
    "fig1": {"artwork": partial(main.supplied_asset, key="fig1")},
    "fig2": {
        "a": main.atlas,
        "b": main.null_benchmark,
        "c_surface": main.simulation_surfaces,
        "c_umap": main.simulation_maps,
        "d": partial(main.simulation_comparison, panel="d"),
        "e": partial(main.simulation_comparison, panel="e"),
        "f": main.subcluster_maps,
        "g": main.receptors,
    },
    "fig3": {
        "a": main.phenotype_heatmap,
        "b": main.regional_boxes,
        "c": main.regional_enrichment,
        "d": main.oxygen,
        "e": main.myelin,
        "f": main.pathways,
    },
    "fig4": {
        "a_prediction": main.prediction,
        "a_umap": main.svg_maps,
        "b": main.gene_dotplot,
        "c": main.gene_prioritization,
        "d": main.gsea_curves,
    },
    "fig5": {
        **{p: partial(main.animal_measurements, panel=p) for p in "adefi"},
        **{
            p: partial(main.supplied_asset, key=f"fig5_{p}")
            for p in ["a_images", "b", "c", "g", "h"]
        },
    },
    "ed1": {
        "a": partial(main.supplied_asset, key="ed1_a"),
        **{p: partial(main.null_benchmark, figure="ed1", panel=p) for p in "bcdefghij"},
    },
    "ed2": {
        "a": partial(main.supplied_asset, key="ed2_a"),
        "b": extended.simulation_correlations,
        "c": extended.additional_simulations,
    },
    "ed3": {
        "a": main.subcluster_maps,
        "b": extended.subcluster_markers,
        "c": extended.subcluster_surfaces,
        "d": extended.subcluster_correlations,
        "e": partial(extended.subcluster_correlations, scores=True),
        "f": extended.subcluster_boxes,
    },
    "ed4": {
        **{p: partial(extended.additional_phenotypes, panel=p) for p in "abcef"},
        "d": partial(main.pathways, oxygen_only=True),
    },
    "ed5": {
        "a": partial(main.gene_dotplot, down=True),
        "b": partial(main.gsea_curves, cell_type="PVALB"),
        "c": partial(extended.key_gene_maps, gene="TMEM196"),
        "d": partial(extended.key_gene_maps, gene="ITGA11"),
    },
    "ed6": {
        "a": extended.nr4a2,
        **{p: partial(extended.mouse_counts, panel=p) for p in "ceg"},
        **{p: partial(main.supplied_asset, key=f"ed6_{p}") for p in "bdf"},
    },
    "supp1": {p: partial(supplementary.simulation_weights, panel=p) for p in "ab"},
    "supp2": {p: partial(supplementary.bulk_heatmap, panel=p) for p in "abc"},
    "supp3": {"a": supplementary.receptor_stability},
    "supp4": {"a_f": supplementary.receptor_maps},
    "supp5": {
        **{p: partial(main.receptors, figure="supp5", panel=p) for p in "abcde"},
        "f": supplementary.receptor_ranks,
    },
    "supp6": {
        "a": partial(supplementary.module_network, adhesion=True),
        "b": partial(supplementary.module_eigengenes, module6=True),
        "c": supplementary.gwas_terms,
    },
    "supp7": {
        "a_network": supplementary.module_network,
        "a_m6": supplementary.module6_network,
        **{p: partial(supplementary.preservation, panel=p) for p in "bc"},
        "d": partial(supplementary.module_eigengenes, restricted=False),
        "e": supplementary.module_eigengenes,
    },
    "supp8": {p: partial(supplementary.robustness, panel=p) for p in "abc"},
    "supp9": {"a_l": supplementary.gene_size_curves},
}

# These panels require only the publisher's openly available XLSX source data.
SOURCE_ONLY = {
    "fig2": ["b", "d", "e", "g"],
    "fig3": ["a", "b", "c"],
    "fig4": ["a_prediction", "b", "c"],
    "fig5": list("adefi"),
    "ed1": list("bcdefghij"),
    "ed3": ["b", "f"],
    "ed5": ["a"],
    "ed6": list("ceg"),
    "supp1": list("ab"),
    "supp2": list("abc"),
    "supp3": ["a"],
    "supp5": list("abcdef"),
    "supp6": ["c"],
    "supp7": list("bc"),
    "supp9": ["a_l"],
}
