"""The S3 explainer notebook still runs, and still agrees with src/ and data/.

Why this test exists: `notebooks/s3_explainer.ipynb` explains F2 by doing four
things the plain way -- the loop-absent coin at one vertex written out by hand,
the trapped states found as the vectors every step leaves unchanged up to sign,
the loop-failure limit from that count, and the bootstrap of the coherent peak
as an explicit loop -- and claims each agrees with `src/` and with what
`scripts/run_s3.py` produced.  This test keeps those claims true.

If it goes red, either the notebook no longer executes from a clean kernel, or
one of its plain-way numbers has drifted from `src.lqw`, `src.attract.t_free`,
`data/raw/s3/exact_loop.npz` or `data/proc/f2.csv`; the assertion message says
which.  Each number is computed by the notebook's own code, never copied from
the side it is compared with.

Not a Section 7 check and no C number; tolerance 1e-3 (Section 15.1).
"""
import csv
import os
import unittest

import numpy as np

import _ctx
from src.attract import t_free
from src.lqw import ArcGraph, torus2d
from test_notebook import TOL, results_of, run_notebook

NOTEBOOK = os.path.join(_ctx.ROOT, 'notebooks', 's3_explainer.ipynb')
F2_CSV = os.path.join(_ctx.ROOT, 'data', 'proc', 'f2.csv')
EXACT = os.path.join(_ctx.ROOT, 'data', 'raw', 's3', 'exact_loop.npz')

#: The local vector at w the notebook's hand coin acts on: four arcs, then the
#: loop.  Stated in the notebook too; if it is changed there, change it here.
LOCAL_VECTOR = [0.1, 0.2, 0.3, 0.4, 0.5]


def torus_walk(L):
    """The L x L torus at beta = 1, marked at (L//2, L//2), as in the notebook."""
    return ArcGraph(torus2d(L), (L // 2, L // 2), 4 / (L * L))


class TestS3Notebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(NOTEBOOK):
            raise AssertionError(f'{NOTEBOOK} does not exist: task S3b of '
                                 f'agent-spec.md Section 5 has not been done')
        cls.res = results_of(run_notebook(NOTEBOOK))

    def test_hand_coin(self):
        """The loop-absent coin written by hand agrees with src's coin: 3x3 torus, the
        loop of the marked vertex absent, applied to the vector that holds
        LOCAL_VECTOR on the marked vertex's local components and 0 elsewhere.
        All five components are compared, not P: any orthogonal map at w would
        leave the squared norm there unchanged."""
        A = torus_walk(3)
        psi = np.zeros(A.D)
        psi[A.marked_mask] = LOCAL_VECTOR
        present = np.ones(A.N, bool)
        present[A.marked] = False
        out = A.coin(psi, *A.loop_coin_weights(present))[A.marked_mask]
        for k, (hand, code) in enumerate(zip(self.res['hand_coin_w'], out)):
            self.assertAlmostEqual(hand, code, delta=TOL,
                                   msg=f'component {k} at w: the notebook\'s hand-written '
                                       f'loop-absent coin no longer agrees with src.lqw '
                                       f'coin + loop_coin_weights')

    def test_free_count(self):
        """The common -1 eigenvectors of every step, counted by the notebook on the
        4x4 torus with loops failing, are as many as src.attract.t_free finds."""
        self.assertEqual(self.res['free_count_4x4'], t_free(torus_walk(4)).shape[1],
                         msg='the notebook\'s count of states every step negates no '
                             'longer matches dim T_free from src.attract.t_free')

    def test_loop_limit(self):
        """The notebook's own count m on the 16x16 torus is the stored dim T_free,
        exactly, and (d_w + 1)/(D - m) is the stored exact loop-failure limit.
        The count is compared first and exactly: at 1e-3 the limit alone would
        pass even with m = 0, since 5/1280 and 5/1026 differ by only 9.7e-4."""
        with np.load(EXACT) as f:
            exact = float(f['P'])
            dim_free = int(f['dimTfree'])
        self.assertEqual(self.res['free_count_16'], dim_free,
                         msg='the notebook\'s count of states every step negates on the '
                             '16x16 torus no longer matches dim T_free in '
                             'data/raw/s3/exact_loop.npz')
        self.assertAlmostEqual(self.res['loop_limit_16'], exact, delta=TOL,
                               msg='the notebook\'s loop-failure limit no longer agrees '
                                   'with data/raw/s3/exact_loop.npz')

    def test_bootstrap(self):
        """The bootstrap written as a plain loop gives the peak error in f2.csv at p_loop = 0.1."""
        with open(F2_CSV) as fh:
            row = next(r for r in csv.DictReader(fh) if float(r['p_loop']) == 0.1)
        self.assertAlmostEqual(self.res['peak_se_0.1'], float(row['peak_se']), delta=TOL,
                               msg='the notebook\'s hand bootstrap no longer gives the '
                                   'peak error in data/proc/f2.csv')


if __name__ == '__main__':
    unittest.main()
