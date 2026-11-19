"""C14: F5's data hold what F5 claims.  In data/proc/f5.csv the run-averaged P_t
equals the mean of the 32 p_loop = 0 runs in data/raw/s3/, and the noiseless P_t
equals that of U_E^t psi0 (to 1e-12 over the first 300 steps per Section 7, and
to 1e-11 across all 6000 steps).  In data/proc/f5_lines.csv,
P_closed equals the value S2 wrote for the 16x16 torus at beta = 1, P0bar equals
Section 6.5, and the uniform level is 1/256.

Why it exists: F5 draws five curves, and its caption tells the reader what each
one is.  A curve read from the wrong runs (another p_loop, another seed), a
noiseless trace shifted by one step, or a reference line taken at another beta
would all draw a plausible picture.  So each column is checked against the
source it claims, recomputed here by a different route: the noiseless P_t with
the dense matrix U_E, not the step function the script uses, and P_closed from
the file S2 wrote, not by calling the closed form again.

If it goes red, scripts/run_s6.py wrote something other than what F5's caption
says, and the figure must not be used until that is fixed.

Where its numbers come from: data/raw/s3/ and data/raw/s2/, written by S3 and
S2.  The only new literal is the uniform level 1/256.
"""
import csv
import importlib.util
import os
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import _ctx
from src.attract import noiseless_time_average
from src.lqw import ArcGraph, torus2d

PROC = os.path.join(_ctx.ROOT, 'data', 'proc')
RAW_S3 = os.path.join(_ctx.ROOT, 'data', 'raw', 's3')
S2_EXACT = os.path.join(_ctx.ROOT, 'data', 'raw', 's2', 'exact_torus_point_b1.npz')
RUNS = 32
T = 6000
HEAD = 300    # Section 7, C14: 1e-12 over the first 300 steps


def torus16():
    return ArcGraph(torus2d(16), (8, 8), 4 / 256)


class TestC14F5Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(PROC, 'f5.csv'), newline='') as fh:
            cls.rows = list(csv.DictReader(fh))
        with open(os.path.join(PROC, 'f5_lines.csv'), newline='') as fh:
            cls.lines = {r['name']: float(r['value']) for r in csv.DictReader(fh)}

    def column(self, key):
        return np.array([float(r[key]) for r in self.rows])

    def test_one_row_per_step(self):
        np.testing.assert_array_equal(self.column('t'), np.arange(1, T + 1))

    def test_run_average_is_the_mean_of_the_32_raw_runs(self):
        runs = []
        for r in range(RUNS):
            with np.load(os.path.join(RAW_S3, f'ploop0_r{r}.npz')) as f:
                self.assertEqual(float(f['p_loop']), 0.0)
                self.assertEqual(float(f['p']), 0.01)
                self.assertEqual(float(f['beta']), 1.0)
                runs.append(f['P_t'])
        np.testing.assert_allclose(self.column('P_avg'), np.mean(runs, axis=0),
                                   rtol=0, atol=1e-12)

    def test_noiseless_column_is_U_E_to_the_power_t(self):
        A = torus16()
        U = A.unitary(np.ones(A.E, dtype=bool))
        psi = A.psi0()
        expected = np.empty(T)
        for t in range(T):
            psi = U @ psi
            expected[t] = float(np.sum(psi[A.marked_mask] ** 2))
        noiseless = self.column('P_noiseless')
        np.testing.assert_allclose(noiseless[:HEAD], expected[:HEAD],
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(noiseless, expected,
                                   rtol=0, atol=1e-11)

    def test_reference_lines(self):
        with np.load(S2_EXACT) as f:
            self.assertEqual(float(f['beta']), 1.0)
            p_closed_s2 = float(f['P'])
        self.assertAlmostEqual(self.lines['P_closed'], p_closed_s2, delta=1e-12)
        self.assertAlmostEqual(self.lines['Pbar0'], noiseless_time_average(torus16()),
                               delta=1e-10)
        self.assertEqual(self.lines['uniform'], 1 / 256)

    def test_legend_clears_the_coherent_peak(self):
        path = os.path.join(_ctx.ROOT, 'figures', 'fig_f5.py')
        spec = importlib.util.spec_from_file_location('fig_f5', path)
        fig_f5 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fig_f5)
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            fig_f5.OUT = os.path.join(tmp, 'f5.pdf')
            fig_f5.OUT_PROV = os.path.join(tmp, 'f5.provenance.txt')
            os.chdir(_ctx.ROOT)
            try:
                fig_f5.main()
                fig = plt.gcf()
                ax = fig.axes[0]
                bbox = ax.get_legend().get_window_extent()
                for label, y in (('noisy peak', 0.715), ('noiseless peak', 0.975)):
                    px, py = ax.transData.transform((35, y))
                    self.assertFalse(bbox.contains(px, py),
                                     msg=f'F5 legend covers the t = 35 {label}')
            finally:
                plt.close('all')
                os.chdir(here)


if __name__ == '__main__':
    unittest.main()
