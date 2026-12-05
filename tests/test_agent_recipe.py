"""Execute the documented recipe with synthetic data and selected components."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

from test_tutorial import cells, model_inputs


class AgentRecipeTests(unittest.TestCase):
    def test_selected_components_and_both_directions_preserve_cached_input(self):
        guide = (Path(__file__).resolve().parents[1] /
                 "skills/zoom-analysis/references/workflow.md").read_text()
        config = json.loads(re.findall(r"```json\n(.*?)\n```", guide, re.S)[0])
        recipe = re.findall(r"```python\n(.*?)\n```", guide, re.S)[-1]
        config.update(components=None, candidate_components=[1, 2], cv=4,
                      selection_repeats=1, prediction_repeats=1, gene_size=3, gene_bins=2,
                      directions=["positive", "negative"], output="results")
        expression, phenotype, nulls, ds = model_inputs(genes=96)
        reference = cells(genes=96)
        reference.layers["gss"] = reference.X.copy()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for key, frame in [("expression", expression), ("phenotype", phenotype),
                               ("nulls", nulls), ("ds", ds)]:
                frame.to_csv(root / config[key])
            reference.write_h5ad(root / config["adata"])
            original = hashlib.sha256((root / config["adata"]).read_bytes()).hexdigest()
            (root / "analysis.json").write_text(json.dumps(config))
            previous = Path.cwd()
            try:
                os.chdir(root)
                with patch("zoom.sc_tool.compute_gss", side_effect=AssertionError("GSS recomputed")), \
                        patch("zoom.nulls.available_cpus", return_value=1):
                    namespace = {"__name__": "__main__"}
                    exec(compile(recipe, "documented_agent_recipe", "exec"), namespace)
            finally:
                os.chdir(previous)
            report = json.loads((root / "results/analysis.json").read_text())
            self.assertIn(report["selected_components"], [1, 2])
            self.assertEqual(report["status"], "core_complete")
            self.assertEqual(report["downstream_status"], "not_run")
            self.assertTrue(np.isfinite(list(report["performance"].values())).all())
            for direction in ["positive", "negative"]:
                table = pd.read_csv(root / f"results/cell_scores_{direction}.csv", index_col=0)
                self.assertEqual(len(table), reference.n_obs)
                np.testing.assert_allclose(table.norm_score,
                                           namespace["scores_by_direction"][direction].norm_score)
            saved = ad.read_h5ad(root / "results/cached_gss.h5ad")
            self.assertIn("gss", saved.layers)
            np.testing.assert_allclose(saved.obs.norm_score,
                                       namespace["scores_by_direction"]["negative"].norm_score)
            self.assertEqual(hashlib.sha256((root / config["adata"]).read_bytes()).hexdigest(), original)


if __name__ == "__main__":
    unittest.main()
