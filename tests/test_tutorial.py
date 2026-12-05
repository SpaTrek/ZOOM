"""Bounded, offline tests of tutorial entry points and numerical regressions.

Run with: python -m unittest discover -s tests -v
Synthetic data only; these tests do not establish biological reproducibility.
"""
import tempfile
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import nibabel as nib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import gmean, rankdata
from statsmodels.stats.multitest import multipletests

from zoom import ZOOM, ZOOM_SC, prepare, sc_tool as sct, pls_tool as pls
from zoom import data_loader as dl


def cells(n=48, genes=24):
    rng = np.random.default_rng(40)
    data = rng.poisson(3, size=(n, genes)).astype(float)
    data[:n // 2, :genes // 2] += 4
    obj = ad.AnnData(sp.csr_matrix(data),
                     obs=pd.DataFrame({'Subcluster': ['a', 'b'] * (n // 2)},
                                      index=[f'cell{i}' for i in range(n)]),
                     var=pd.DataFrame(index=[f'gene{i}' for i in range(genes)]))
    return obj


def model_inputs(genes=24):
    rng = np.random.default_rng(51)
    expression = pd.DataFrame(rng.normal(size=(32, genes)),
                              index=[f'r{i}' for i in range(32)],
                              columns=[f'gene{i}' for i in range(genes)])
    target = expression.iloc[:, 0] - expression.iloc[:, 1] + rng.normal(0, .2, 32)
    sbp = target.to_frame('FG2_synthetic')
    permutations = pd.DataFrame({i: rng.permutation(target) for i in range(8)}, index=sbp.index)
    ds = pd.DataFrame({'DS': np.linspace(.5, 1, genes)}, index=expression.columns)
    return expression, sbp, permutations, ds


def gbh_inputs(pvalues, categorical=False):
    n = len(pvalues)
    obs = pd.DataFrame({'group': ['a'] * (n // 2) + ['b'] * (n - n // 2)},
                       index=[f'c{i}' for i in range(n)])
    if categorical:
        obs['group'] = pd.Categorical(obs.group, categories=['a', 'b', 'unused'])
    return ad.AnnData(sp.csr_matrix((n, 1)), obs=obs), pd.DataFrame({'pval': pvalues}, index=obs.index)


class GroupBHTests(unittest.TestCase):
    def test_frozen_published_ordinary_case(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/group_bh.json').read_text())
        obj, scores = gbh_inputs(fixture['pvalues'])
        obj.obs['group'] = fixture['groups']
        out = sct.group_bh(obj, scores, 'pval', 'group', fixture['alpha'])
        np.testing.assert_array_equal(out.p_adj, fixture['p_adj'])
        np.testing.assert_array_equal(out['p_fdr0.1'], fixture['significant'])

    def test_no_discoveries_string_and_category(self):
        for categorical in [False, True]:
            obj, scores = gbh_inputs([.5, .6, .7, .8], categorical)
            out = sct.group_bh(obj, scores, 'pval', 'group', .1)
            np.testing.assert_array_equal(out.p_adj, np.ones(4))
            self.assertTrue(out['p_fdr0.1'].eq('False').all())

    def test_group_without_discoveries_and_unused_category(self):
        outputs = []
        for category in [False, True]:
            obj, scores = gbh_inputs([.001, .5, .7, .8], category)
            outputs.append(sct.group_bh(obj, scores, 'pval', 'group', .1))
        pd.testing.assert_series_equal(outputs[0].p_adj, outputs[1].p_adj)
        np.testing.assert_allclose(outputs[0].p_adj, [.001, .25, 1, 1])

    def test_no_discoveries_at_threshold(self):
        obj, scores = gbh_inputs([.1, .1, .5, 1])
        out = sct.group_bh(obj, scores, 'pval', 'group', .1)
        self.assertTrue(out.p_adj.eq(1).all())

    def test_all_discoveries_preserved(self):
        obj, scores = gbh_inputs([.001, .002, .003, .004])
        self.assertTrue(sct.group_bh(obj, scores, 'pval', 'group', .1)['p_fdr0.1'].eq('True').all())

    def test_cell_order_and_input_not_mutated(self):
        obj, scores = gbh_inputs([.001, .5, .03, .8])
        original = scores.copy()
        a = sct.group_bh(obj, scores, 'pval', 'group', .1)
        b = sct.group_bh(obj, scores.iloc[::-1], 'pval', 'group', .1)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(scores, original)

    def test_empty(self):
        obj, scores = gbh_inputs([])
        out = sct.group_bh(obj, scores, 'pval', 'group', .1)
        self.assertTrue(out.empty)
        self.assertIn('p_adj', out)

    def test_invalid_values_and_labels(self):
        for p in [np.nan, np.inf, -1, 2]:
            obj, scores = gbh_inputs([p, .5])
            with self.assertRaises(ValueError):
                sct.group_bh(obj, scores, 'pval', 'group', .1)
        obj, scores = gbh_inputs([.01, .5])
        obj.obs.loc['c0', 'group'] = None
        with self.assertRaisesRegex(ValueError, 'labels'):
            sct.group_bh(obj, scores, 'pval', 'group', .1)
        with self.assertRaises(ValueError):
            sct.group_bh(obj, scores.iloc[:1], 'pval', 'group', .1)


class TutorialTests(unittest.TestCase):
    def test_gss_raw_dense_and_sparse(self):
        a = cells()
        b = a.copy()
        b.X = b.X.toarray()
        sct.compute_gss(a, d=5, n_jobs=1)
        # Equidistant cells can have different KNN tie ordering for sparse/dense
        # input. Compare GSS using the same graph, not two independent tie breaks.
        b.obsp['distances'] = a.obsp['distances'].copy()
        sct.compute_gss(b, d=5, n_jobs=1)
        np.testing.assert_allclose(a.layers['gss'].toarray(), b.layers['gss'].toarray(), rtol=2e-6)
        self.assertTrue(np.isfinite(a.layers['gss'].data).all())
        self.assertIn('gss_max', a.uns['GENE_STATS'])
        self.assertNotIn('rank', a.layers)

    def test_gss_existing_graph_matches_published_formula(self):
        obj = cells(n=8, genes=6)
        expression = obj.X.toarray()
        ranks = rankdata(expression, axis=1).astype(np.float32)
        neighbors = [(np.arange(i + 1, i + 4) % 8) for i in range(8)]
        obj.layers['rank'] = ranks
        obj.obsp['distances'] = sp.csr_matrix((np.ones(24), (np.repeat(np.arange(8), 3),
                                                          np.concatenate(neighbors))), shape=(8, 8))
        means, fractions = gmean(ranks, axis=0), (expression > 0).mean(axis=0)
        expected = []
        for indices in neighbors:
            values = gmean(ranks[indices], axis=0) / means
            values[(values < 1) | ((expression[indices] > 0).mean(axis=0) < fractions)] = 0
            expected.append(np.exp(values ** 2) - 1)
        sct.compute_gss(obj, 1, d=50)  # Original positional n_jobs interface.
        np.testing.assert_allclose(obj.layers['gss'].toarray(), expected, rtol=2e-6)

    def test_gss_limit_warns_without_changing_scores(self):
        a, b = cells(), cells()
        sct.compute_gss(a, n_jobs=1, d=5)
        with self.assertWarns(FutureWarning):
            sct.compute_gss(b, n_jobs=1, d=5, gss_limit=1)
        np.testing.assert_array_equal(a.layers['gss'].toarray(), b.layers['gss'].toarray())

    def test_gss_parallel_matches_serial(self):
        a, b = cells(n=8, genes=6), cells(n=8, genes=6)
        sct.compute_gss(a, n_jobs=1, d=3)
        b.obsp['distances'] = a.obsp['distances'].copy()
        sct.compute_gss(b, n_jobs=2, d=3)
        np.testing.assert_array_equal(a.layers['gss'].toarray(), b.layers['gss'].toarray())

    def test_raw_constructor_and_missing_ds(self):
        expression, sbp, perms, ds = model_inputs()
        obj = ZOOM_SC(cells(), expression, sbp, perms, DS=ds, QC=False,
                      best_comp=2, cv=4, d=5, n_jobs=1)
        self.assertIn('DS', obj.adata.uns['GENE_STATS'])
        self.assertIn('gss_max', obj.adata.uns['GENE_STATS'])
        self.assertTrue(np.isfinite(obj.adata.X.data).all())
        with self.assertRaisesRegex(ValueError, 'Provide DS'):
            ZOOM_SC(cells(), expression, sbp, perms, processed=True, n_jobs=1)

    def test_processed_inputs_align_and_reuse_gss(self):
        expression, sbp, perms, ds = model_inputs()
        data = cells()
        data.layers['gss'] = data.X.copy()
        original = data.X.toarray()
        data = data[:, ::-1].copy()
        with patch.object(sct, 'compute_gss', side_effect=AssertionError('Unexpected GSS recomputation')):
            obj = ZOOM_SC(data, expression, sbp, perms, processed=True, DS=ds.iloc[::-1], n_jobs=1)
        np.testing.assert_array_equal(obj.adata.X.toarray(), original)
        pd.testing.assert_series_equal(obj.adata.uns['GENE_STATS'].DS, ds.DS, check_names=False)
        self.assertIs(obj.obs, obj.adata.obs)

    def test_existing_ds_metadata_and_maxima_are_preserved(self):
        expression, sbp, perms, ds = model_inputs()
        data = cells()
        data.layers['gss'] = data.X.copy()
        data.uns['GENE_STATS'] = ds.assign(gss_max=1000)
        obj = ZOOM_SC(data, expression, sbp, perms, processed=True, n_jobs=1)
        self.assertTrue(obj.adata.uns['GENE_STATS'].gss_max.eq(1000).all())

    def test_path_inputs(self):
        expression, sbp, perms, ds = model_inputs()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = cells()
            data.layers['gss'] = data.X.copy()
            data.write_h5ad(root / 'cells.h5ad')
            for name, frame in [('expression', expression), ('sbp', sbp), ('perms', perms), ('ds', ds)]:
                frame.to_csv(root / f'{name}.csv')
            obj = ZOOM_SC(root / 'cells.h5ad', root / 'expression.csv', root / 'sbp.csv',
                          root / 'perms.csv', DS=root / 'ds.csv', processed=True, n_jobs=1)
            self.assertEqual(obj.expression.shape, expression.shape)

    def test_region_alignment_and_missing_regions(self):
        expression, sbp, perms, _ = model_inputs()
        obj = ZOOM(expression, sbp.iloc[::-1], perms.iloc[::-1])
        pd.testing.assert_frame_equal(obj.SBP, sbp)
        pd.testing.assert_frame_equal(obj.SBP_perm, perms)
        with self.assertRaisesRegex(ValueError, 'every expression region'):
            ZOOM(expression, sbp.iloc[1:], perms)

    def test_gene_size_selection_and_q2(self):
        expression, sbp, perms, _ = model_inputs()
        obj = ZOOM(expression, sbp, perms, best_comp=2, cv=4, seed=123, n_jobs=1)
        obj.PLS_report = pd.DataFrame({'p_perm': [.1, .1, .02, .2],
                                       'Weight': [1., 2., 3., 4.], 'Sign': [1, 1, -1, -1]},
                                      index=expression.columns[:4])
        predicted, _ = pls.model_eval(expression[['gene2', 'gene1']], sbp, 2, 4, 3, 123, 1)
        out = obj.test_gene_size([1], repeats_pred=3)
        self.assertAlmostEqual(out.loc[1, 'Q2'], pls.get_Q2(sbp, predicted))
        self.assertEqual(out.index.name, 'gene size')
        self.assertEqual(obj.best_comp, 2)

    def test_min_score_only_controls_display(self):
        expression, sbp, perms, ds = model_inputs()
        data = cells()
        data.layers['gss'] = data.X.copy()
        obj = ZOOM_SC(data, expression, sbp, perms, processed=True, DS=ds, n_jobs=1)
        scores = pd.DataFrame({'norm_score': [2., 4., 5., 8.] * 12,
                               'pval': [.001, .001, .8, .9] * 12}, index=obj.obs.index)
        with patch.object(sct, 'score_cell_zoom', side_effect=lambda *a: scores.copy()):
            obj.get_SBP_score(False, 2, min_score=3)
            first = obj.SBP_scores.copy()
            self.assertTrue(obj.obs.sig_score.iloc[[0, 2, 3]].isna().all())
            self.assertEqual(obj.obs.sig_score.iloc[1], 4)
            obj.get_SBP_score(False, 2, min_score=10)
        pd.testing.assert_frame_equal(first.drop(columns='sig_score'), obj.SBP_scores.drop(columns='sig_score'))
        self.assertTrue(obj.obs.sig_score.isna().all())

    def test_small_tutorial_pipeline(self):
        expression, sbp, perms, ds = model_inputs()
        data = cells()
        sct.compute_gss(data, d=5, n_jobs=1)
        obj = ZOOM_SC(data, expression, sbp, perms, processed=True, DS=ds,
                      best_comp=2, cv=4, n_jobs=1)
        obj.cv_PLSR(repeats_pred=3)
        self.assertTrue(np.isfinite([obj.PLS_r, obj.PLS_Q2, obj.PLS_p_perm]).all())
        obj.get_gene_contrib(metric='VIP')
        self.assertTrue(np.isfinite(obj.test_gene_size([2, 3], repeats_pred=2)).all().all())
        obj.get_SBP_score(False, 2, n_genebin=2, fdr_method='group_bh', group='Subcluster', min_score=3)
        self.assertTrue(np.isfinite(obj.SBP_scores[['norm_score', 'pval', 'p_adj']]).all().all())
        self.assertTrue(obj.obs.p_adj.between(0, 1).all())
        result = obj.GSEA({'term1': list(expression.columns[:6]), 'term2': list(expression.columns[8:14])},
                          min_size=3, max_size=20)
        np.testing.assert_allclose(result.p_perm_fdr, multipletests(result.p_perm, method='fdr_bh')[1])
        self.assertIs(result, obj.gsea_res)
        nested = obj.GSEA({'library': {'term1': list(expression.columns[:6])}}, min_size=3, max_size=20)
        self.assertIs(nested, obj.gsea_res)
        self.assertIn('p_perm_fdr', nested['library'])


class GSSCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expression, cls.sbp, cls.perms, cls.ds = model_inputs()
        cls.cached = cells()
        sct.compute_gss(cls.cached, d=5, n_jobs=1)
        model = ZOOM(cls.expression, cls.sbp, cls.perms, best_comp=2, cv=4, n_jobs=1)
        model.get_gene_contrib(metric='VIP')
        cls.report = model.PLS_report
        cls.weights = model.weight_perm
        cls.signs = model.sign_perm

    def construct(self, data, **kwargs):
        options = dict(DS=self.ds, best_comp=2, cv=4, n_jobs=1)
        options.update(kwargs)
        obj = ZOOM_SC(data, self.expression, self.sbp, self.perms, **options)
        obj.PLS_report = self.report.copy()
        obj.weight_perm = self.weights.copy()
        obj.sign_perm = self.signs.copy()
        return obj

    def score(self, obj, size):
        obj.get_SBP_score(False, size, n_genebin=2,
                          fdr_method='group_bh', group='Subcluster')
        result = obj.SBP_scores.copy()
        self.assertTrue(np.isfinite(result[['raw_score', 'norm_score', 'pval', 'p_adj']]).all().all())
        return result

    def test_same_instance_gene_size_changes_never_recompute_gss(self):
        obj = self.construct(self.cached.copy(), processed=True)
        before = obj.adata.X.copy()
        stats = obj.adata.uns['GENE_STATS'].copy()
        with patch.object(sct, 'compute_gss', side_effect=AssertionError('GSS recomputed')), \
             patch.object(sct, 'rank_expression', side_effect=AssertionError('Ranks recomputed')), \
             patch.object(sct, '_ensure_neighbors', side_effect=AssertionError('Neighbors recomputed')):
            first = self.score(obj, 2)
            other = self.score(obj, 3)
            again = self.score(obj, 2)
        pd.testing.assert_frame_equal(first, again)
        self.assertFalse(np.allclose(first.raw_score, other.raw_score))
        np.testing.assert_array_equal(obj.adata.X.toarray(), before.toarray())
        pd.testing.assert_frame_equal(obj.adata.uns['GENE_STATS'], stats)

    def test_missing_gss_is_computed_only_once(self):
        for processed in (False, True):
            with self.subTest(processed=processed), \
                 patch.object(sct, 'compute_gss', wraps=sct.compute_gss) as compute:
                obj = self.construct(cells(), processed=processed, QC=False, d=5)
                first = self.score(obj, 2)
                self.score(obj, 3)
                again = self.score(obj, 2)
                self.assertEqual(compute.call_count, 1)
            pd.testing.assert_frame_equal(first, again)
            np.testing.assert_array_equal(obj.adata.X.toarray(), self.cached.layers['gss'].toarray())

    def test_gss_layer_retained_without_extra_matrix_copy(self):
        for dense in (False, True):
            with self.subTest(dense=dense):
                data = self.cached.copy()
                if dense:
                    data.layers['gss'] = data.layers['gss'].toarray()
                obj = self.construct(data, processed=True)
                self.assertIn('gss', obj.adata.layers)
                self.assertIs(obj.adata.X, obj.adata.layers['gss'])
                self.assertIn('gss', data.layers)
                actual = obj.adata.X if dense else obj.adata.X.toarray()
                np.testing.assert_array_equal(actual, self.cached.layers['gss'].toarray())
                np.testing.assert_array_equal(data.X.toarray(), self.cached.X.toarray())

    def test_existing_gss_skips_raw_qc_with_default_processed(self):
        data = self.cached[:, ::-1].copy()
        with patch.object(sct, 'preprocess', side_effect=AssertionError('Raw QC repeated')), \
             patch.object(sct, 'compute_gss', side_effect=AssertionError('GSS recomputed')):
            # These thresholds would remove every cell/gene if raw QC ran.
            obj = self.construct(data, min_genes=10000, min_cells=10000)
        self.assertEqual(obj.adata.shape, self.cached.shape)
        np.testing.assert_array_equal(obj.adata.X.toarray(), self.cached.layers['gss'].toarray())
        pd.testing.assert_series_equal(obj.adata.uns['GENE_STATS'].DS, self.ds.DS, check_names=False)

    def test_reconstruct_from_object_reuses_gss_and_scores(self):
        first = self.construct(self.cached.copy(), processed=True)
        expected = self.score(first, 2)
        for processed in (False, True):
            with self.subTest(processed=processed), \
                 patch.object(sct, 'compute_gss', side_effect=AssertionError('GSS recomputed')):
                rebuilt = self.construct(first.adata, processed=processed, DS=None)
                actual = self.score(rebuilt, 2)
            pd.testing.assert_frame_equal(expected, actual)
            np.testing.assert_array_equal(first.adata.X.toarray(), rebuilt.adata.X.toarray())

    def test_h5ad_roundtrip_reuses_gss_and_scores(self):
        first = self.construct(self.cached.copy(), processed=True)
        expected = self.score(first, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cached_gss.h5ad'
            first.adata.write_h5ad(path)
            with patch.object(sct, 'compute_gss', side_effect=AssertionError('GSS recomputed')):
                restored = self.construct(path, DS=None)
                actual = self.score(restored, 2)
        # AnnData converts repeated string annotations to categorical on disk.
        actual['Subcluster'] = actual['Subcluster'].astype(expected['Subcluster'].dtype)
        pd.testing.assert_frame_equal(expected, actual)
        np.testing.assert_array_equal(first.adata.X.toarray(), restored.adata.X.toarray())


class ResourceTests(unittest.TestCase):
    def test_local_hcp_inputs_and_missing_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            image, info = Path(directory) / 'donor.nii.gz', Path(directory) / 'info.csv'
            image.touch()
            info.touch()
            out = prepare.fetch_atlas('HCP-MMP', image={'9861': image}, info=info)
            self.assertEqual(out['image'], {'9861': image})
            with self.assertRaises(FileNotFoundError):
                prepare.fetch_atlas('HCP-MMP', image=image.parent / 'absent.nii.gz', info=info)
        with self.assertRaisesRegex(ValueError, 'Automatic HCP-MMP download'):
            prepare.fetch_atlas('HCP-MMP')

    def test_surface_fetch_keeps_neuromaps_interface(self):
        with patch.object(prepare, '_fetch_surface_atlas', return_value={'sphere': 'test'}) as fetch:
            self.assertEqual(prepare.fetch_atlas('fsLR', '32k'), {'sphere': 'test'})
            fetch.assert_called_once_with('fsLR', '32k', url=None, data_dir=None, verbose=1)

    def test_medial_wall_local_indices_do_not_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savetxt(root / 'lh.medial_wall.fsaverage.41k.txt', [40000], fmt='%d')
            np.savetxt(root / 'rh.medial_wall.fsaverage.41k.txt', [40001], fmt='%d')
            indices = prepare.fetch_medial_wall('fsaverage', '41k', 'both', medial_wall_dir=root)
            self.assertEqual(indices, [40000, 80963])
            np.savetxt(root / 'lh.medial_wall.fsaverage.41k.txt', [-1], fmt='%d')
            with self.assertRaises(ValueError):
                prepare.fetch_medial_wall('fsaverage', '41k', 'L', medial_wall_dir=root)

    def test_neuromaps_medial_mask_polarity_and_offset(self):
        with patch.object(prepare, 'get_vertex_num', return_value=3), \
                patch.object(prepare, '_fetch_surface_atlas', return_value={'medial': ('l', 'r')}), \
                patch.object(prepare, 'load_data', side_effect=[np.array([1, 0, 1]), np.array([0, 1, 1])]):
            self.assertEqual(prepare.fetch_medial_wall('fsLR', '32k', 'both'), [1, 3])

    def test_bilateral_gifti_and_pathlib(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = (Path(directory) / 'l.gii', Path(directory) / 'r.gii')
            for path, values in zip(paths, [[1., 2., 3.], [4., 5., 6.]]):
                nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.array(values, dtype=np.float32))]), path)
            with patch.object(dl, 'get_vertex_num', return_value=6):
                np.testing.assert_array_equal(dl.load_gii(paths, 'fsLR', '32k', 'both'), np.arange(1, 7))

    def test_process_sbp_uses_explicit_resources(self):
        def gifti(values):
            return nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.array(values, dtype=np.float32))])
        with patch.object(prepare, 'fetch_medial_wall', return_value=[1]) as wall, \
                patch.object(prepare, '_fetch_surface_atlas', return_value={'sphere': ('left', 'right')}) as fetch, \
                patch.object(prepare, 'get_vertex_num', return_value=4), \
                patch.object(dl, 'get_vertex_num', return_value=4), \
                patch.object(prepare, 'get_parcel_centroids', return_value=(np.ones((4, 3)), np.zeros(4))), \
                patch.object(prepare, 'gen_spinsamples', return_value=np.tile(np.arange(3)[:, None], (1, 2))):
            sbp, null = prepare.process_SBP(gifti([1, 2, 3, 4]), gifti([1, 0, 1, 2]),
                                           'fsLR', '32k', 'L', 2, 123,
                                           data_dir='cache', medial_wall_dir='indices')
        wall.assert_called_once_with('fsLR', '32k', 'L', 'cache', 'indices')
        fetch.assert_called_once_with('fsLR', '32k', data_dir='cache')
        np.testing.assert_array_equal(sbp.loc[[1, 2], 'SBP'], [2, 4])
        np.testing.assert_array_equal(null.loc[[1, 2]].values, [[2, 2], [4, 4]])

    def test_r_missing_scripts_and_stage_failure(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'script_dir'):
                sct.run_hdWGCNA_py(None, '.', 'cells.rds', 'cell', 'batch', 'pca', True)
        with tempfile.TemporaryDirectory(prefix='zoom R space ') as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                sct.run_hdWGCNA_py(None, root, 'cells.rds', 'cell', 'batch', 'pca', True, script_dir=root)
            for name in ['Metacell.R', 'run_hdWGCNA.R', 'ModulePreservation.R', 'cells.rds']:
                (root / name).touch()
            with patch.object(sct.shutil, 'which', return_value='/path/Rscript'), \
                    patch.object(sct.subprocess, 'run') as run:
                sct.run_hdWGCNA_py(None, root, 'cells.rds', 'cell', 'batch', 'pca', True, script_dir=root)
                self.assertEqual(run.call_count, 3)
                self.assertEqual(run.call_args_list[0].args[0][1], str((root / 'Metacell.R').resolve()))
                self.assertEqual(run.call_args_list[0].args[0][3], 'cells.rds')
                self.assertTrue(run.call_args.kwargs['check'])
                run.reset_mock()
                run.side_effect = subprocess.CalledProcessError(1, 'Rscript')
                with self.assertRaises(subprocess.CalledProcessError):
                    sct.run_hdWGCNA_py(None, root, 'cells.rds', 'cell', 'batch', 'pca', True, script_dir=root)
                self.assertEqual(run.call_count, 1)


class RegionTests(unittest.TestCase):
    def test_deg_direction_and_documented_column(self):
        obj = cells(n=24, genes=6)
        obj.obs['group'] = 'class'
        scores = pd.DataFrame({'norm_score': [4.] * 12 + [0.] * 12,
                               'p_fdr0.1': ['True'] * 12 + ['False'] * 12}, index=obj.obs.index)
        for method in ['logreg', 't-test']:
            sct.downstream_DEG(obj, scores, .1, 3, 'group', method, 100)
            ranking = obj.uns['DEG']['class']
            self.assertEqual(list(ranking.columns), ['Deviation'])
            self.assertGreater(ranking.loc['gene0', 'Deviation'], 0)
        scores['p_fdr0.1'] = 'False'
        sct.downstream_DEG(obj, scores, .1, 3, 'group', 'logreg', 100)
        self.assertEqual(obj.uns['DEG'], {})

    def test_donor_region_enrichment_and_zero_cells(self):
        obj = cells(n=24, genes=6)
        obj.obs['group'] = 'class'
        obj.obs['region'] = ['A'] * 4 + ['B'] * 4 + ['A'] * 4 + ['B'] * 4 + ['A'] * 4 + ['B'] * 4
        obj.obs['donor'] = ['one'] * 8 + ['two'] * 8 + ['no_discoveries'] * 8
        scores = pd.DataFrame({'norm_score': [4] * 24, 'p_fdr0.1': ['False'] * 24}, index=obj.obs.index)
        scores.loc[obj.obs.index[[0, 1, 8, 12]], 'p_fdr0.1'] = 'True'
        sct.downstream_region_enrich(obj, scores, .1, 3, 'group', 'region', None, None, 'donor')
        result = obj.uns['Region Enrichment']['class']
        self.assertEqual(list(result.index), ['A', 'B'])
        np.testing.assert_allclose(result['Mean'], [1.5, .5])
        np.testing.assert_allclose(result['Std'], [.5, .5])
        self.assertTrue(result['p-fdr'].between(0, 1).all())
        self.assertEqual(result.attrs['donor_ids'], ['one', 'two'])
        sct.downstream_region_enrich(obj, scores, .1, 3, 'group', 'region', None, None)
        self.assertIn('Region Enrichment', obj.uns['Region Enrichment']['class'])

    def test_single_donor_is_untestable(self):
        obj = cells(n=8, genes=6)
        obj.obs['region'], obj.obs['donor'], obj.obs['group'] = 'A', 'one', 'class'
        scores = pd.DataFrame({'norm_score': [4] * 8, 'p_fdr0.1': ['True'] * 4 + ['False'] * 4}, index=obj.obs.index)
        sct.downstream_region_enrich(obj, scores, .1, 3, 'group', 'region', None, None, 'donor')
        self.assertTrue(obj.uns['Region Enrichment']['class']['p-fdr'].isna().all())

    def test_no_regional_enrichment_does_not_become_significant(self):
        obj = cells(n=8, genes=6)
        obj.obs['region'], obj.obs['group'] = 'A', 'class'
        obj.obs['donor'] = ['one'] * 4 + ['two'] * 4
        scores = pd.DataFrame({'norm_score': [4.] * 8,
                               'p_fdr0.1': ['True', 'False'] * 4}, index=obj.obs.index)
        sct.downstream_region_enrich(obj, scores, .1, 3, 'group', 'region', None, None, 'donor')
        self.assertEqual(obj.uns['Region Enrichment']['class'].loc['A', 'p-fdr'], 1)


if __name__ == '__main__':
    unittest.main()
