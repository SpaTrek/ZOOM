"""Regression checks for data identity, scoring parity and scientific edge cases."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from reproduction.config import Paths
from reproduction import data
from reproduction.prepare import receptor_expression
from reproduction.robustness import overlap


class ReproductionTests(unittest.TestCase):
    def test_alignment_uses_identifiers(self):
        frame = pd.DataFrame({"value": [20, 10]}, index=["b", "a"])
        self.assertEqual(
            data.align(frame, pd.Index(["a", "b"])).value.tolist(), [10, 20]
        )
        with self.assertRaises(ValueError):
            data.align(frame, pd.Index(["c"]))

    def test_outputs_do_not_overwrite_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = Paths(root / "data", root / "sources", root / "results", 1)
            original = paths.data / "input.csv"
            original.parent.mkdir()
            original.write_text("original")
            paths.result("input.csv").write_text("derived")
            self.assertEqual(original.read_text(), "original")
            self.assertEqual(paths.input("input.csv").read_text(), "derived")
            for invalid in ["../input.csv", "/input.csv"]:
                with self.assertRaises(ValueError):
                    paths.result(invalid)

    def test_receptor_export_reads_distinct_layers(self):
        genes = ["OPRM1", "OPRK1", "HTR1A", "HTR4", "GABRA5", "CNR1"]
        for storage in [sparse.csr_matrix, sparse.csc_matrix]:
            with self.subTest(
                storage=storage
            ), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                paths = Paths(root / "data", root / "sources", root / "results", 1)
                obs = pd.Index(["cell3", "cell1", "cell2"])
                rna = np.arange(18, dtype=float).reshape(3, 6)
                gss = np.square(rna + 2)
                reference = ad.AnnData(
                    storage(rna),
                    obs=pd.DataFrame(index=obs),
                    var=pd.DataFrame(index=genes),
                )
                reference.layers["gss"] = storage(gss)
                target = paths.data / "dataset_reannot/adult_ctx_gss.h5ad"
                target.parent.mkdir(parents=True)
                reference.write_h5ad(target)
                metadata = pd.DataFrame(
                    {
                        "Supercluster": "NN",
                        "Cluster": "OPC",
                        "Subcluster": "OPC_1",
                        "UMAP1": 0.0,
                        "UMAP2": 1.0,
                    },
                    index=obs[::-1],
                )
                target = paths.data / "source_data/sc_dataset/sc_dataset.csv"
                target.parent.mkdir(parents=True)
                metadata.to_csv(target)
                result = receptor_expression(paths)
                np.testing.assert_array_equal(
                    result[[gene + "_X" for gene in genes]], rna[::-1]
                )
                np.testing.assert_array_equal(
                    result[[gene + "_gss" for gene in genes]], gss[::-1]
                )

    def test_overlap_distinguishes_zero_from_undefined(self):
        self.assertEqual(overlap([1, 0], [0, 1]), 0)
        self.assertEqual(overlap([1, 1, 0], [1, 0, 1]), 0.5)
        self.assertTrue(np.isnan(overlap([0, 0], [1, 0])))

    def test_parallel_scdrs_matches_upstream(self):
        import scdrs.method
        from reproduction.scdrs_parallel import score_cell_parallel

        rng = np.random.RandomState(42)
        matrix = rng.gamma(2, 1, size=(80, 120))
        genes = pd.Index([f"gene{i}" for i in range(120)])
        cells = pd.Index([f"cell{i}" for i in range(80)])
        for covariates in [False, True]:
            with self.subTest(covariates=covariates):
                reference = ad.AnnData(
                    sparse.csc_matrix(matrix),
                    obs=pd.DataFrame(index=cells),
                    var=pd.DataFrame(index=genes),
                )
                params = {
                    "FLAG_SPARSE": True,
                    "FLAG_COV": covariates,
                    "GENE_STATS": pd.DataFrame(
                        {
                            "mean": matrix.mean(axis=0),
                            "var": matrix.var(axis=0),
                            "var_tech": 0.5,
                            "mean_var": 0,
                        },
                        index=genes,
                    ),
                }
                if covariates:
                    params.update(
                        COV_MAT=pd.DataFrame(rng.normal(size=(80, 2)), index=cells),
                        COV_BETA=pd.DataFrame(
                            rng.normal(0, 0.02, (120, 2)), index=genes
                        ),
                        COV_GENE_MEAN=pd.Series(matrix.mean(axis=0), index=genes),
                    )
                reference.uns["SCDRS_PARAM"] = params
                arguments = dict(
                    gene_list=list(genes[:12]),
                    n_ctrl=30,
                    n_genebin=1,
                    random_seed=123,
                    return_ctrl_raw_score=True,
                    return_ctrl_norm_score=True,
                )
                expected = scdrs.method.score_cell(reference.copy(), **arguments)
                actual = score_cell_parallel(reference.copy(), n_jobs=2, **arguments)
                pd.testing.assert_frame_equal(actual, expected, atol=1e-6, rtol=1e-6)

    def test_notebooks_are_clean_and_portable(self):
        paper = Path(__file__).resolve().parents[1]
        notebooks = list((paper / "figures").glob("*.ipynb")) + list(
            (paper / "analyses").glob("*.ipynb")
        )
        self.assertEqual(len(notebooks), 31)
        for filename in notebooks:
            with self.subTest(filename=filename.name):
                notebook = json.loads(filename.read_text())
                for cell in notebook["cells"]:
                    source = "".join(cell["source"])
                    self.assertNotIn("/slurm/", source)
                    self.assertNotIn("/Users/", source)
                    self.assertFalse(
                        any("\u4e00" <= character <= "\u9fff" for character in source)
                    )
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        self.assertIsNone(cell["execution_count"])
                        compile(source, str(filename), "exec")


if __name__ == "__main__":
    unittest.main()
