"""Exercise installed command entry points and compare results with the API."""
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd

from zoom import ZOOM, ZOOM_SC
from zoom.cli import main, _read_matrix
from test_tutorial import cells, model_inputs


class CLITests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="zoom cli ")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.expression, self.sbp, self.perms, self.ds = model_inputs()
        labels = ["001", "1", "NA"] + [f"r{i}" for i in range(3, 32)]
        for frame in (self.expression, self.sbp, self.perms):
            frame.index = labels
        self.expression.to_csv(self.root / "expression.csv")
        self.sbp.reindex(labels[::-1] + ["unused_region"]).to_csv(self.root / "sbp.csv")
        self.perms.reindex(labels[::-1] + ["unused_region"]).to_csv(
            self.root / "permutations.csv"
        )
        self.ds.reindex(list(self.ds.index) + ["unused_gene"]).to_csv(
            self.root / "ds.csv"
        )
        self.base = [
            "run",
            "--expression",
            str(self.root / "expression.csv"),
            "--sbp",
            str(self.root / "sbp.csv"),
            "--permutations",
            str(self.root / "permutations.csv"),
            "--components",
            "2",
            "--n-jobs",
            "1",
        ]

    def invoke(self, name, extra=(), console=False):
        command = (
            [str(Path(sys.executable).with_name("zoom"))]
            if console
            else [sys.executable, "-m", "zoom"]
        )
        output = self.root / name
        result = subprocess.run(
            command + self.base + ["--output-dir", str(output)] + list(extra),
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((output / "run.json").read_text())
        self.assertEqual(report["status"], "complete")
        return output, report

    def test_console_and_module_match_api_with_spatial_label_alignment(self):
        expected = ZOOM(
            self.expression, self.sbp, self.perms, best_comp=2, cv=4, n_jobs=1
        )
        expected.cv_PLSR(repeats_pred=2)
        expected.get_gene_contrib()
        output, report = self.invoke(
            "genes", ["--prediction-repeats", "2", "--cv", "4"], console=True
        )
        actual = pd.read_csv(output / "gene_contributions.csv", index_col=0)
        pd.testing.assert_frame_equal(actual, expected.PLS_report)
        predictions = pd.read_csv(
            output / "predictions.csv",
            index_col=0,
            converters={0: str},
            keep_default_na=False,
        )
        np.testing.assert_allclose(predictions, expected.PLS_performance["Predictions"])
        self.assertEqual(list(predictions.index), list(self.expression.index))
        self.assertAlmostEqual(report["performance"]["r"], expected.PLS_r)
        self.assertAlmostEqual(report["performance"]["Q2"], expected.PLS_Q2)
        self.assertEqual(report["performance"]["p_perm"], expected.PLS_p_perm)
        module, report = self.invoke("module")
        pd.testing.assert_frame_equal(
            pd.read_csv(module / "gene_contributions.csv", index_col=0), actual
        )
        self.assertIsNone(report["performance"])
        self.assertFalse((module / "predictions.csv").exists())

    def test_single_cell_gss_persistence_and_gene_size_changes(self):
        source = self.root / "cells.h5ad"
        cells().write_h5ad(source)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        options = [
            "--processed",
            "--neighbors",
            "5",
            "--gene-bins",
            "4",
            "--fdr-method",
            "group_bh",
            "--group",
            "Subcluster",
            "--save-adata",
        ]
        first, report = self.invoke(
            "cells",
            options
            + [
                "--adata",
                str(source),
                "--ds",
                str(self.root / "ds.csv"),
                "--gene-size",
                "2",
            ],
        )
        self.assertFalse(report["reused_gss"])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
        expected = ZOOM_SC(
            cells(),
            self.expression,
            self.sbp,
            self.perms,
            best_comp=2,
            processed=True,
            DS=self.ds,
            d=5,
            n_jobs=1,
        )
        expected.get_gene_contrib()
        expected.get_SBP_score(
            True, 2, n_genebin=4, fdr_method="group_bh", group="Subcluster"
        )
        actual = pd.read_csv(first / "cell_scores.csv", index_col=0)
        for column in ("raw_score", "norm_score", "pval", "p_adj", "sig_score"):
            np.testing.assert_allclose(
                actual[column],
                expected.SBP_scores[column],
                rtol=2e-6,
                atol=1e-7,
                equal_nan=True,
            )
        cached = ad.read_h5ad(first / "scored.h5ad")
        np.testing.assert_array_equal(
            cached.layers["gss"].toarray(), expected.adata.layers["gss"].toarray()
        )
        for size in (3, 2):
            output, report = self.invoke(
                f"reuse{size}",
                options
                + ["--adata", str(first / "scored.h5ad"), "--gene-size", str(size)],
            )
            self.assertTrue(report["reused_gss"])
            restored = ad.read_h5ad(output / "scored.h5ad")
            np.testing.assert_array_equal(
                restored.layers["gss"].toarray(), cached.layers["gss"].toarray()
            )
        pd.testing.assert_frame_equal(
            pd.read_csv(output / "cell_scores.csv", index_col=0), actual
        )

    def test_alternative_gene_metrics_with_parallel_workers(self):
        for metric in ("RC", "PLS1"):
            with self.subTest(metric=metric):
                expected = ZOOM(
                    self.expression, self.sbp, self.perms, best_comp=2, n_jobs=1
                )
                expected.get_gene_contrib(metric=metric, n_boot=8)
                output, _ = self.invoke(
                    metric, ["--metric", metric, "--bootstraps", "8", "--n-jobs", "2"]
                )
                actual = pd.read_csv(output / "gene_contributions.csv", index_col=0)
                pd.testing.assert_frame_equal(actual, expected.PLS_report)

    def test_invalid_inputs_fail_without_overwriting_results(self):
        output = self.root / "protected"
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_text("existing results")
        errors = io.StringIO()
        with redirect_stderr(errors):
            self.assertEqual(main(self.base + ["--output-dir", str(output)]), 1)
        self.assertEqual(marker.read_text(), "existing results")
        self.assertIn("existing results are preserved", errors.getvalue())
        output = self.root / "invalid"
        for extra, message in (
            (["--components", "100"], "--components"),
            (["--n-jobs", "0"], "n_jobs"),
            (["--fdr-method", "group_bh"], "requires --adata"),
        ):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(
                    main(self.base + ["--output-dir", str(output)] + extra), 1
                )
                self.assertIn(message, errors.getvalue())
                self.assertFalse(output.exists())
        self.sbp.iloc[1:].to_csv(self.root / "sbp.csv")
        with redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main(self.base + ["--output-dir", str(output)]), 1)
        self.assertIn("finite data for every expression region", errors.getvalue())
        self.assertFalse(output.exists())
        (self.root / "expression.csv").write_text("region,gene,gene\nr0,1,2\n")
        with redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main(self.base + ["--output-dir", str(output)]), 1)
        self.assertIn("unique column names", errors.getvalue())

    def test_numeric_csv_identifiers_remain_strings(self):
        path = self.root / "numeric_regions.csv"
        path.write_text(",SBP\n001,2\n1,3\n9999999999999999999,4\n")
        frame = _read_matrix(path, "sbp")
        self.assertEqual(list(frame.index), ["001", "1", "9999999999999999999"])
