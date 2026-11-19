"""Deterministic unit, data-integrity, and figure-smoke checks closing coverage
gaps across `src/`, `data/proc/`, and `figures/`.

Why these checks exist:
  1. `loop_closed_form` was previously called only by `scripts/run_s1.py` and
     `scripts/run_s3.py`, never directly by `tests/`, leaving both its general
     formula and its `dim T_free == 0` branch on trees untested.
  2. Every `closed_form` check in `tests/` used a vertex-transitive graph where
     `deg[marked] == deg[0]`; irregular graphs (`P4`, `two triangles`) distinguish
     the marked vertex degree from `deg[0]`.
  3. `ArcGraph.exact_dynamics` at `0 < p < 1` and `ArcGraph.run_mc` at nonzero
     `p_loop > 0` (against `loop_channel_superop`) were not directly exercised.
  4. `data/proc/t1.csv` and `data/proc/f1.csv` had LaTeX/notebook checks on
     subsets of rows, not direct numerical checks against `src/` and
     `data/raw/s2/`.
  5. `figures/fig_f1.py` and `figures/fig_f2.py` were not exercised during
     `make test`.
  6. `noiseless_time_average` guards (`D <= 1280` and clean circular gap),
     cancellation-free `loop_coin_weights`, F1's `\times` torus label, and T1's
     dirty-tree provenance tag.

Not Section 7 checks; they carry no C number.
"""
import csv
import importlib.util
import math
import os
import tempfile
import unittest
from unittest import mock

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import _ctx
from scripts import run_s1, run_s2
from src.attract import (attractor_dims, closed_form, generators,
                         loop_closed_form, noiseless_time_average)
from src.lqw import (ArcGraph, cycle, path4, random_regular6, tail_mean,
                     torus2d, two_triangles)


def irregular_ell(G):
    n = G.number_of_nodes()
    return {v: G.degree(v) / n for v in G.nodes()}


class TestLoopClosedForm(unittest.TestCase):
    def test_loop_closed_form_matches_exact_channel_on_cycle_and_torus(self):
        for G, marked, ell, expected_dim in [
            (cycle(4), 0, 2 / 4, 0),
            (random_regular6(), 0, 3 / 6, 1),
            (torus2d(3), (1, 1), 4 / 9, 6),
        ]:
            A = ArcGraph(G, marked, ell)
            lf = loop_closed_form(A)
            self.assertEqual(lf['dimTfree'], expected_dim)
            self.assertAlmostEqual(lf['overlap'], 0.0, delta=1e-14)
            expected_p = (A.deg[A.marked] + 1.0) / (A.D - expected_dim)
            self.assertAlmostEqual(lf['P'], expected_p, delta=1e-14)
            even, odd = A.exact_limit(A.loop_channel_superop(0.3, 0.1))
            self.assertAlmostEqual(lf['P'], even, delta=1e-10)
            self.assertAlmostEqual(even, odd, delta=1e-12)

    def test_loop_closed_form_on_tree_and_irregular_graphs(self):
        G_p4 = path4()
        for marked, expected_deg in [(1, 2), (0, 1)]:
            A = ArcGraph(G_p4, marked, irregular_ell(G_p4))
            lf = loop_closed_form(A)
            self.assertEqual(lf['dimTfree'], 0)
            self.assertEqual(lf['overlap'], 0.0)
            self.assertAlmostEqual(lf['P'], (expected_deg + 1.0) / A.D, delta=1e-15)
            even, odd = A.exact_limit(A.loop_channel_superop(0.3, 0.15))
            self.assertAlmostEqual(lf['P'], even, delta=1e-10)
            self.assertAlmostEqual(even, odd, delta=1e-12)

        # Two odd cycles (triangles) in G - w admit no alternating zero-sum edge vector
        G_tt = two_triangles()
        A_tt = ArcGraph(G_tt, 6, irregular_ell(G_tt))
        lf_tt = loop_closed_form(A_tt)
        self.assertEqual(lf_tt['dimTfree'], 0)
        self.assertAlmostEqual(lf_tt['P'], 3.0 / A_tt.D, delta=1e-14)
        even, odd = A_tt.exact_limit(A_tt.loop_channel_superop(0.3, 0.1))
        self.assertAlmostEqual(lf_tt['P'], even, delta=1e-10)
        self.assertAlmostEqual(even, odd, delta=1e-12)


class TestIrregularClosedForm(unittest.TestCase):
    def test_irregular_closed_form_matches_exact_channel(self):
        G_p4 = path4()
        G_tt = two_triangles()
        cases = [
            (G_p4, 1, 2, 2),     # internal vertex: deg[1] = 2 != deg[0] = 1, c = 2
            (G_p4, 0, 1, 3),     # leaf vertex: deg[0] = 1, c = 1
            (G_tt, 6, 2, 7),     # cut-vertex: deg[6] = 2 != deg[0] = 3, c = 2
        ]
        for G, marked, exp_tp, exp_tm in cases:
            A = ArcGraph(G, marked, irregular_ell(G))
            cf = closed_form(A)
            self.assertEqual(cf['dimTp'], exp_tp)
            self.assertEqual(cf['dimTm'], exp_tm)
            even, odd = A.exact_limit(A.channel_superop(0.3))
            self.assertAlmostEqual(cf['P'], even, delta=1e-10)
            self.assertAlmostEqual(even, odd, delta=1e-12)


class TestExactDynamicsAndLoopMC(unittest.TestCase):
    def test_exact_dynamics_matches_step_by_step_superoperator(self):
        A = ArcGraph(cycle(4), 0, 2 / 4)
        Phi = A.channel_superop(0.3)
        dyn = A.exact_dynamics(0.3, 8)
        psi0 = A.psi0()
        r = np.outer(psi0, psi0).ravel()
        expected = []
        for _ in range(8):
            r = Phi @ r
            expected.append(A.success_from_vec(r))
        np.testing.assert_allclose(dyn, expected, rtol=0, atol=1e-14)
        self.assertGreater(abs(dyn[1] - dyn[0]), 1e-2)

    def test_run_mc_with_nonzero_p_loop_matches_loop_channel(self):
        A = ArcGraph(cycle(4), 0, 2 / 4)
        p, p_loop, T, runs = 0.2, 0.25, 6, 4000
        samples = np.array([
            A.run_mc(p, T, np.random.default_rng(20000 + r),
                     p_loop=p_loop,
                     rng_loop=np.random.default_rng([20000 + r, 1]))
            for r in range(runs)
        ])
        mc_mean = samples.mean(axis=0)
        mc_se = samples.std(axis=0, ddof=1) / math.sqrt(runs)
        exact = A.exact_dynamics(p, T, Phi=A.loop_channel_superop(p, p_loop))
        exact_doubled = A.exact_dynamics(p, T, Phi=A.loop_channel_superop(p, 2 * p_loop))
        for t in range(T):
            self.assertLessEqual(abs(mc_mean[t] - exact[t]), 4 * mc_se[t],
                                 msg=f'step {t + 1}: mc={mc_mean[t]} exact={exact[t]}')
        # Guard that this ensemble genuinely resolves p_loop from 2 * p_loop
        max_sep_sigma = float(np.max(np.abs(exact - exact_doubled) / mc_se))
        self.assertGreater(max_sep_sigma, 8.0)


class TestProcTablesIntegrity(unittest.TestCase):
    def test_t1_csv_reproduces_closed_forms_and_fast_channels(self):
        t1_path = os.path.join(_ctx.ROOT, 'data', 'proc', 't1.csv')
        with open(t1_path, newline='') as fh:
            stored = list(csv.DictReader(fh))
        specs = list(run_s1.rows())
        self.assertEqual(len(stored), len(specs))

        for row, (label, G, marked, ell, beta, regular, p_loop) in zip(stored, specs):
            A = ArcGraph(G, marked, ell)
            self.assertEqual(row['graph'], label)
            self.assertEqual(int(row['N']), A.N)
            self.assertEqual(int(row['E']), A.E)
            self.assertEqual(int(row['d_w']), int(A.deg[A.marked]))
            even_stored = float(row['P_exact_even'])
            odd_stored = float(row['P_exact_odd'])
            self.assertAlmostEqual(even_stored, odd_stored, delta=1e-12)

            if p_loop is None:
                cf = closed_form(A)
                self.assertEqual(int(row['dimTp']), cf['dimTp'])
                self.assertEqual(int(row['dimTm']), cf['dimTm'])
                self.assertEqual(int(row['predicted_count']),
                                 cf['dimTp'] ** 2 + cf['dimTm'] ** 2 + 1)
                p_closed_stored = float(row['P_closed'])
                self.assertAlmostEqual(p_closed_stored, cf['P'], delta=1e-13)
                self.assertAlmostEqual(float(row['abs_diff']),
                                       abs(p_closed_stored - even_stored), delta=1e-16)
                self.assertAlmostEqual(float(row['abs_diff']),
                                       abs(cf['P'] - even_stored), delta=1e-13)
                self.assertAlmostEqual(float(row['t1']), cf['t1'], delta=1e-13)
                self.assertAlmostEqual(float(row['t2']), cf['t2'], delta=1e-13)
                self.assertAlmostEqual(float(row['t3']), cf['t3'], delta=1e-13)
                self.assertAlmostEqual(cf['P'], even_stored, delta=1e-10)
                if regular:
                    self.assertAlmostEqual(float(row['Pbar0']),
                                           noiseless_time_average(A), delta=1e-11)
                if A.D <= 30:
                    even, odd = A.exact_limit(A.channel_superop(run_s1.P_EXACT))
                    fixed, _ = attractor_dims(generators(A), A.D)
                    self.assertEqual(int(row['fixed_points']), fixed)
                    self.assertAlmostEqual(even_stored, even, delta=1e-12)
                    self.assertAlmostEqual(odd_stored, odd, delta=1e-12)
                    self.assertAlmostEqual(float(row['abs_diff']),
                                           abs(cf['P'] - even), delta=1e-12)
            else:
                lf = loop_closed_form(A)
                self.assertEqual(int(row['dimTfree']), lf['dimTfree'])
                self.assertEqual(int(row['predicted_count']), 1 + lf['dimTfree'] ** 2)
                p_loop_stored = float(row['P_loop'])
                self.assertAlmostEqual(p_loop_stored, lf['P'], delta=1e-13)
                self.assertAlmostEqual(float(row['abs_diff']),
                                       abs(p_loop_stored - even_stored), delta=1e-16)
                self.assertAlmostEqual(float(row['abs_diff']),
                                       abs(lf['P'] - even_stored), delta=1e-13)
                self.assertAlmostEqual(lf['P'], even_stored, delta=1e-10)
                if A.D <= 30:
                    even, odd = A.exact_limit(A.loop_channel_superop(run_s1.P_EXACT, p_loop))
                    fixed, _ = attractor_dims(generators(A, loop=True), A.D)
                    self.assertEqual(int(row['fixed_points']), fixed)
                    self.assertAlmostEqual(even_stored, even, delta=1e-12)
                    self.assertAlmostEqual(odd_stored, odd, delta=1e-12)
                    self.assertAlmostEqual(float(row['abs_diff']),
                                           abs(lf['P'] - even), delta=1e-12)

    def test_f1_csv_matches_s2_raw_archives(self):
        f1_path = os.path.join(_ctx.ROOT, 'data', 'proc', 'f1.csv')
        raw_dir = os.path.join(_ctx.ROOT, 'data', 'raw', 's2')
        with open(f1_path, newline='') as fh:
            rows = list(csv.DictReader(fh))
        mc_rows = [r for r in rows if r['kind'] == 'mc']
        curve_rows = [r for r in rows if r['kind'] == 'curve']
        self.assertEqual(len(mc_rows), 2 * len(run_s2.BETAS))
        self.assertEqual(len(curve_rows), 2 * len(run_s2.CURVE))

        idx_mc = 0
        idx_curve = 0
        for name in ('torus', 'cube'):
            for beta in run_s2.BETAS:
                row = mc_rows[idx_mc]
                idx_mc += 1
                self.assertEqual(row['graph'], name)
                self.assertAlmostEqual(float(row['beta']), beta, delta=1e-15)
                plateaus = []
                for r in range(run_s2.RUNS):
                    with np.load(os.path.join(raw_dir, f'{name}_b{beta:g}_r{r}.npz')) as f:
                        plateaus.append(tail_mean(f['P_t']))
                mean = float(np.mean(plateaus))
                se = float(np.std(plateaus, ddof=1) / math.sqrt(run_s2.RUNS))
                with np.load(os.path.join(raw_dir, f'exact_{name}_point_b{beta:g}.npz')) as f:
                    exact = float(f['P'])
                z = (mean - exact) / se
                self.assertAlmostEqual(float(row['plateau']), mean, delta=1e-12)
                self.assertAlmostEqual(float(row['se']), se, delta=1e-12)
                self.assertAlmostEqual(float(row['exact']), exact, delta=1e-12)
                self.assertAlmostEqual(float(row['z']), z, delta=1e-11)
                self.assertLessEqual(abs(z), 3.0)
            for k in range(len(run_s2.CURVE)):
                row = curve_rows[idx_curve]
                idx_curve += 1
                self.assertEqual(row['graph'], name)
                with np.load(os.path.join(raw_dir, f'exact_{name}_curve_k{k:02d}.npz')) as f:
                    self.assertAlmostEqual(float(row['beta']), float(f['beta']), delta=1e-15)
                    self.assertAlmostEqual(float(row['exact']), float(f['P']), delta=1e-12)


class TestFigureRenderSmoke(unittest.TestCase):
    def test_fig_f1_and_fig_f2_render_to_temp_dir(self):
        here = os.getcwd()
        for mod_name, script_name, stem in [
            ('fig_f1', 'fig_f1.py', 'f1'),
            ('fig_f2', 'fig_f2.py', 'f2'),
        ]:
            path = os.path.join(_ctx.ROOT, 'figures', script_name)
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            with tempfile.TemporaryDirectory() as tmp:
                mod.OUT = os.path.join(tmp, f'{stem}.pdf')
                mod.OUT_PROV = os.path.join(tmp, f'{stem}.provenance.txt')
                os.chdir(_ctx.ROOT)
                try:
                    mod.main()
                    with open(mod.OUT, 'rb') as fh:
                        self.assertTrue(fh.read(5).startswith(b'%PDF-'))
                    with open(mod.OUT_PROV) as fh:
                        prov = fh.read()
                    self.assertIn(f'artifact: {stem.upper()}', prov)
                finally:
                    plt.close('all')
                    os.chdir(here)


class TestCodeAndBuildHygiene(unittest.TestCase):
    def test_noiseless_time_average_enforces_section_6_5_cap(self):
        A_big = ArcGraph(torus2d(17), (0, 0), 4 / 289)
        self.assertGreater(A_big.D, 1280)
        with self.assertRaises(ValueError):
            noiseless_time_average(A_big)

    def test_noiseless_time_average_rejects_ambiguous_circle_cut(self):
        A = ArcGraph(cycle(4), 0, 2 / 4)
        with self.assertRaises(RuntimeError):
            noiseless_time_average(A, cluster_tol=1.5)

    def test_loop_coin_weights_avoids_catastrophic_cancellation(self):
        A = ArcGraph(cycle(4), 0, 1e17)
        _, norm2 = A.loop_coin_weights(np.zeros(A.N, dtype=bool))
        np.testing.assert_array_equal(norm2, A.deg)

    def test_fig_f1_torus_label_and_tab_t1_dirty_provenance(self):
        f1_path = os.path.join(_ctx.ROOT, 'figures', 'fig_f1.py')
        f1_spec = importlib.util.spec_from_file_location('fig_f1_check', f1_path)
        f1_mod = importlib.util.module_from_spec(f1_spec)
        f1_spec.loader.exec_module(f1_mod)
        self.assertEqual(f1_mod.LABELS['torus'], r'$16\times16$ torus')

        t1_path = os.path.join(_ctx.ROOT, 'figures', 'tab_t1.py')
        t1_spec = importlib.util.spec_from_file_location('tab_t1_check', t1_path)
        t1_mod = importlib.util.module_from_spec(t1_spec)
        t1_spec.loader.exec_module(t1_mod)
        fake = mock.Mock(stdout='deadbeef-dirty\n')
        with mock.patch.object(t1_mod.subprocess, 'run', return_value=fake) as m_run:
            self.assertEqual(t1_mod.commit(), 'deadbeef-dirty')
            m_run.assert_called_once_with(
                ['git', 'describe', '--always', '--dirty', '--abbrev=40'],
                capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
