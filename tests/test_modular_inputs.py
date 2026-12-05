"""Numerical and input-contract checks for modular spatial/AHBA preparation."""
import importlib.util
import unittest
from unittest.mock import patch

import abagen
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from abagen.correct import keep_stable_genes

from zoom import ZOOM, generate_nulls
from zoom.ahba import abagen_ctx
from zoom import prepare


class SpatialNullTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.coords = rng.normal(size=(60, 3))
        self.coords /= np.linalg.norm(self.coords, axis=1)[:, None]
        self.values = pd.Series(
            self.coords[:, 0] + 0.2 * rng.normal(size=60),
            index=[f"parcel{i}" for i in range(60)],
        )
        self.distances = cdist(self.coords, self.coords)

    def test_spin_matches_upstream_and_preserves_rng(self):
        from neuromaps.nulls.spins import gen_spinsamples

        state = np.random.get_state()
        expected = self.values.to_numpy()[
            gen_spinsamples(self.coords, np.zeros(60), n_rotate=3, seed=9)
        ]
        actual = generate_nulls(
            self.values, n_perm=3, seed=9, null_kwargs={"coords": self.coords}
        )
        np.testing.assert_array_equal(actual, expected)
        after = np.random.get_state()
        for a, b in zip(state, after):
            np.testing.assert_array_equal(a, b)

    def test_precomputed_orientation_and_label_alignment(self):
        values = self.values.iloc[:3]
        square = pd.DataFrame(np.arange(9).reshape(3, 3), index=values.index)
        actual = generate_nulls(
            values,
            "precomputed",
            3,
            null_kwargs={"surrogates": square.iloc[::-1].T, "permutation_axis": 0},
        )
        np.testing.assert_array_equal(actual, square)
        with self.assertRaisesRegex(ValueError, "identifiers"):
            generate_nulls(
                values,
                "precomputed",
                3,
                null_kwargs={"surrogates": square.reset_index(drop=True)},
            )
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            generate_nulls(
                values,
                "precomputed",
                3,
                null_kwargs={"surrogates": np.full((3, 3), np.nan)},
            )

    def test_callback_flows_into_pls_with_nonstandard_labels(self):
        def callback(values, n_perm, seed, n_jobs):
            rng = np.random.RandomState(seed)
            return np.column_stack([rng.permutation(values) for _ in range(n_perm)])

        target = self.values.iloc[:20]
        permutations = generate_nulls(target, callback, 4, seed=77)
        expression = pd.DataFrame(
            np.random.RandomState(5).normal(size=(20, 5)), index=target.index
        )
        model = ZOOM(
            expression,
            target.to_frame(),
            permutations.iloc[::-1],
            best_comp=2,
            cv=4,
            n_jobs=1,
        )
        model.cv_PLSR(repeats_pred=1)
        self.assertTrue(np.isfinite(model.PLS_r))
        self.assertTrue(np.isfinite(model.PLS_p_perm))
        pd.testing.assert_index_equal(model.SBP_perm.index, expression.index)

    def test_invalid_options_fail_before_generation(self):
        for count in [0, -1, 2.5, True]:
            with self.assertRaises(ValueError):
                generate_nulls(self.values, n_perm=count)
        with self.assertRaisesRegex(ValueError, "null_kwargs"):
            generate_nulls(self.values, null_kwargs={"seed": 2})
        with self.assertRaisesRegex(ValueError, "method"):
            generate_nulls(self.values, method="SPICE")

    @unittest.skipUnless(
        importlib.util.find_spec("brainsmash"), "Optional BrainSMASH dependency"
    )
    def test_brainsmash_matches_both_upstream_backends(self):
        from brainsmash.mapgen.base import Base
        from brainsmash.mapgen.sampled import Sampled

        expected = Base(self.values.to_numpy(), self.distances, seed=31, n_jobs=1)(
            n=3
        ).T
        actual = generate_nulls(
            self.values,
            "brainsmash",
            3,
            seed=31,
            n_jobs=1,
            null_kwargs={"D": self.distances},
        )
        np.testing.assert_allclose(actual, expected)
        indices = np.argsort(self.distances, axis=1)
        distances = np.take_along_axis(self.distances, indices, axis=1)
        options = dict(ns=20, knn=50, nh=10)
        expected = Sampled(
            self.values.to_numpy(), distances, indices, seed=31, n_jobs=1, **options
        )(n=3).T
        actual = generate_nulls(
            self.values,
            "brainsmash",
            3,
            seed=31,
            n_jobs=1,
            null_kwargs={"D": distances, "index": indices, **options},
        )
        np.testing.assert_allclose(actual, expected)

    @unittest.skipUnless(
        importlib.util.find_spec("brainspace"), "Optional BrainSpace dependency"
    )
    def test_msr_matches_upstream_with_labeled_weights(self):
        from brainspace.null_models import MoranRandomization

        weights = np.exp(-self.distances)
        np.fill_diagonal(weights, 0)
        expected = (
            MoranRandomization(n_rep=3, random_state=31, tol=1e-6)
            .fit(weights)
            .randomize(self.values.to_numpy())
            .T
        )
        frame = pd.DataFrame(
            weights, index=self.values.index, columns=self.values.index
        )
        actual = generate_nulls(
            self.values,
            "msr",
            3,
            seed=31,
            n_jobs=1,
            null_kwargs={"w": frame.iloc[::-1, ::-1]},
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    @unittest.skipUnless(
        importlib.util.find_spec("eigenstrapping"), "Optional Eigenstrapping dependency"
    )
    def test_eigenstrapping_matches_upstream_and_seed(self):
        from eigenstrapping import SurfaceEigenstrapping

        rng = np.random.RandomState(3)
        modes = rng.normal(size=(60, 15))
        modes -= modes.mean(axis=0)
        modes = np.linalg.qr(modes)[0]
        eigenvalues = np.repeat([2.0, 6.0, 12.0], [3, 5, 7])
        options = dict(
            emodes=modes,
            evals=eigenvalues,
            num_modes=15,
            resample=True,
            medial=np.ones(60, dtype=bool),
        )
        from eigenstrapping.rotations import rotate_matrix

        reference = SurfaceEigenstrapping(
            self.values.to_numpy(), seed=31, n_jobs=1, **options
        )
        # Independent upstream execution with its missing rotation-state argument supplied.
        with patch(
            "eigenstrapping.base.rotate_matrix",
            side_effect=lambda matrix: rotate_matrix(matrix, seed=reference._rs),
        ):
            expected = reference(n=3).T
        actual = generate_nulls(
            self.values, "eigenstrapping", 3, seed=31, n_jobs=1, null_kwargs=options
        )
        repeated = generate_nulls(
            self.values, "eigenstrapping", 3, seed=31, n_jobs=1, null_kwargs=options
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_array_equal(actual, repeated)
        parallel = generate_nulls(
            self.values, "eigenstrapping", 3, seed=31, n_jobs=2, null_kwargs=options
        )
        np.testing.assert_allclose(actual, parallel, atol=1e-10)
        for column in actual:
            np.testing.assert_allclose(np.sort(actual[column]), np.sort(self.values))


class AHBATests(unittest.TestCase):
    def setUp(self):
        self.donors = ["9861", "10021", "12876"]
        rng = np.random.RandomState(5)
        signal = rng.normal(size=(8, 6))
        self.frames = {
            donor: pd.DataFrame(
                signal + rng.normal(size=(8, 6)),
                index=pd.Index(range(1, 9), name="label"),
                columns=[f"g{i}" for i in range(6)],
            )
            for donor in self.donors
        }
        self.counts = pd.DataFrame(1, index=range(1, 9), columns=self.donors)

    def fake_backend(self, **kwargs):
        selected = kwargs["donors"]
        return (
            {d: self.frames[d] for d in selected},
            self.counts[selected],
            "abagen report",
        )

    def test_default_matches_published_formula(self):
        with patch("abagen.get_expression_data", side_effect=self.fake_backend):
            actual, ds = abagen_ctx(None, None, None, donors=self.donors)
        filtered, stability = keep_stable_genes(
            list(self.frames.values()), threshold=0.5, return_stability=True
        )
        expected = pd.concat(filtered).groupby("label").mean()
        pd.testing.assert_frame_equal(actual, expected)
        np.testing.assert_array_equal(ds.DS, stability)

    def test_donor_exclusion_precedes_probe_selection(self):
        with patch(
            "abagen.get_expression_data", side_effect=self.fake_backend
        ) as backend:
            result, ds, details = abagen_ctx(
                None,
                None,
                None,
                donors=self.donors,
                exclude_donors=["9861"],
                donors_threshold=2,
                lr_mirror=None,
                hemisphere=None,
                structures=None,
                probe_selection="average",
                sample_norm="zscore",
                gene_norm=None,
                gene_stability_threshold=0.1,
                stability_percentile=False,
                return_details=True,
            )
        arguments = backend.call_args.kwargs
        self.assertEqual(set(arguments["donors"]), {"10021", "12876"})
        self.assertEqual(arguments["probe_selection"], "average")
        self.assertIsNone(arguments["lr_mirror"])
        self.assertIsNone(arguments["gene_norm"])
        self.assertEqual(details["settings"]["hemisphere"], None)
        self.assertEqual(details["settings"]["stability_percentile"], False)

    def test_anatomy_filter_and_restoration_on_failure(self):
        annotation = pd.DataFrame(
            {
                "hemisphere": ["L", "R", "L"],
                "structure": ["cortex", "cortex", "cerebellum"],
            }
        )
        with patch.object(
            abagen.samples_, "drop_mismatch_samples", return_value=annotation
        ) as original:

            def failing_backend(**kwargs):
                observed = abagen.samples_.drop_mismatch_samples(None, None)
                pd.testing.assert_frame_equal(observed, annotation.iloc[[0]])
                raise RuntimeError("simulated failure")

            with patch("abagen.get_expression_data", side_effect=failing_backend):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    abagen_ctx(None, None, None)
            self.assertIs(abagen.samples_.drop_mismatch_samples, original)

    def test_disabled_gene_filter_keeps_genes_and_estimates_ds(self):
        with patch("abagen.get_expression_data", side_effect=self.fake_backend):
            actual, ds = abagen_ctx(
                None, None, None, donors=self.donors, gene_stability_threshold=None
            )
        self.assertEqual(actual.shape[1], 6)
        self.assertTrue(np.isfinite(ds.DS).all())


if __name__ == "__main__":
    unittest.main()
