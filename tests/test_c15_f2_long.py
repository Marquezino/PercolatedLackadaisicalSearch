"""C15: F2's long runs hold what F2 claims.  Each long run starts as the S3 run of
the same p_loop and seed; the stored blocks give the same plateau as the full
series would; the plateaus of data/proc/f2.csv are the ones the raw files give;
each long run has stopped falling; and every plateau with p_loop > 0 lies on the
loop-failure limit.

Why it exists: a long run keeps only its first 256 steps and 1000 block means,
because the full series of 20 million steps would take gigabytes.  So the plateau
can no longer be recomputed from a full P_t, and a wrong block size or a long run
drawn with other seeds would still draw a plausible point.  The last two tests
carry the physics: a run that has not settled is the fault this task exists to
remove, and the limit at all seven points is the check of the conjectured
loop-failure limit on the 16x16 torus.

If it goes red: the first three tests mean run_s3.py stored something other than
Section 5, S7 says.  A red drift test means T is too short for that p_loop.  A red
limit test on a run that has settled counts against the conjectured limit: report
it, do not adjust T or the tolerance.

Where its numbers come from: data/raw/s3/, data/raw/s3long/ and data/proc/f2.csv.
The run lengths are those of Section 4.
"""
import csv
import math
import os
import unittest

import numpy as np

import _ctx
from scripts.run_s3 import block_means, peak_with_error
from src.attract import loop_closed_form
from src.lqw import ArcGraph, tail_mean, torus2d

RAW_S3 = os.path.join(_ctx.ROOT, 'data', 'raw', 's3')
RAW_LONG = os.path.join(_ctx.ROOT, 'data', 'raw', 's3long')
F2_CSV = os.path.join(_ctx.ROOT, 'data', 'proc', 'f2.csv')
RUNS = 32
HEAD = 256
BLOCKS = 1000
LONG_T = {'0.0001': 20000000, '0.0003': 6667000, '0.001': 2000000, '0.003': 667000, '0.01': 200000}
SHORT = ['0', '0.03', '0.1']


def load_long(p_loop, r):
    with np.load(os.path.join(RAW_LONG, f'ploop{p_loop}_r{r}.npz')) as f:
        return f['head'], f['blocks'], int(f['T'])


def load_s3(p_loop, r):
    with np.load(os.path.join(RAW_S3, f'ploop{p_loop}_r{r}.npz')) as f:
        return f['P_t']


class TestC15F2Long(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(F2_CSV, newline='') as fh:
            cls.rows = {f"{float(r['p_loop']):g}": r for r in csv.DictReader(fh)}

    def test_blocks_give_the_tail_mean_of_the_full_series(self):
        P_t = np.random.default_rng(0).random(8000)
        blocks = block_means(P_t)
        self.assertEqual(len(blocks), BLOCKS)
        self.assertAlmostEqual(float(blocks[-100:].mean()), tail_mean(P_t), delta=1e-12)

    def test_long_runs_have_the_stated_length_and_start_as_the_s3_runs(self):
        for p_loop, T in LONG_T.items():
            for r in range(RUNS):
                head, blocks, stored_T = load_long(p_loop, r)
                self.assertEqual(stored_T, T)
                self.assertEqual(blocks.shape, (BLOCKS,))
                np.testing.assert_array_equal(head, load_s3(p_loop, r)[:HEAD])

    def test_f2_plateaus_are_those_of_the_raw_files(self):
        for p_loop in LONG_T:
            plateaus = [load_long(p_loop, r)[1][-100:].mean() for r in range(RUNS)]
            self.assertAlmostEqual(float(self.rows[p_loop]['plateau']), np.mean(plateaus), delta=1e-12)
            self.assertAlmostEqual(float(self.rows[p_loop]['plateau_se']),
                                   np.std(plateaus, ddof=1) / math.sqrt(RUNS), delta=1e-12)
        for p_loop in SHORT:
            plateaus = [tail_mean(load_s3(p_loop, r)) for r in range(RUNS)]
            self.assertAlmostEqual(float(self.rows[p_loop]['plateau']), np.mean(plateaus), delta=1e-12)
            self.assertAlmostEqual(float(self.rows[p_loop]['plateau_se']),
                                   np.std(plateaus, ddof=1) / math.sqrt(RUNS), delta=1e-12)

    def test_f2_peaks_and_reference_columns_match_raw_and_closed_form(self):
        expected_loop = loop_closed_form(ArcGraph(torus2d(16), (8, 8), 4 / 256))['P']
        for p_loop, row in self.rows.items():
            if p_loop in LONG_T:
                heads = np.array([load_long(p_loop, r)[0] for r in range(RUNS)])
            else:
                heads = np.array([load_s3(p_loop, r)[:HEAD] for r in range(RUNS)])
            peak, peak_se = peak_with_error(heads)
            self.assertAlmostEqual(float(row['peak']), peak, delta=1e-12)
            self.assertAlmostEqual(float(row['peak_se']), peak_se, delta=1e-12)
            self.assertAlmostEqual(float(row['exact_loop']), expected_loop, delta=1e-15)
            self.assertEqual(float(row['uniform']), 1 / 256)

    def test_fixed_time_series_is_the_mean_of_the_same_steps_at_every_point(self):
        # the F2 series at fixed time: steps 5401 to 6000 of the S3 runs, every p_loop
        for p_loop, row in self.rows.items():
            means = [load_s3(p_loop, r)[5400:6000].mean() for r in range(RUNS)]
            self.assertAlmostEqual(float(row['fixed_t']), np.mean(means), delta=1e-12)
            self.assertAlmostEqual(float(row['fixed_t_se']),
                                   np.std(means, ddof=1) / math.sqrt(RUNS), delta=1e-12)

    def test_each_long_point_has_stopped_falling(self):
        # the drift of each run between the last two tenths, compared over the runs
        for p_loop in LONG_T:
            drifts = []
            for r in range(RUNS):
                blocks = load_long(p_loop, r)[1]
                drifts.append(blocks[-100:].mean() - blocks[-200:-100].mean())
            se = np.std(drifts, ddof=1) / math.sqrt(RUNS)
            self.assertLessEqual(abs(np.mean(drifts)), 3 * se, f'p_loop = {p_loop}')

    def test_every_nonzero_point_is_on_the_loop_failure_limit(self):
        for p_loop, row in self.rows.items():
            if p_loop == '0':
                continue
            z = (float(row['plateau']) - float(row['exact_loop'])) / float(row['plateau_se'])
            self.assertLessEqual(abs(z), 3, f'p_loop = {p_loop}: z = {z:+.2f}')


if __name__ == '__main__':
    unittest.main()
