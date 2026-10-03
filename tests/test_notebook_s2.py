"""The S2 explainer notebook still runs, and still agrees with src/ and data/.

Why this test exists: `notebooks/s2_explainer.ipynb` explains F1 by
recomputing three of its ingredients the plain way -- the +1 term from its
one-line formula, the third term with the rest projector built in full, the
plateau of one F1 point by averaging the raw runs by hand -- and claims each
agrees with what `src/` and `scripts/run_s2.py` produced.  Without this test
those claims would go on being printed after the code they describe had
changed.

If it goes red, either the notebook no longer executes from a clean kernel, or
one of its plain-way numbers has drifted from `src.attract.closed_form` or from
`data/proc/f1.csv`; the assertion message says which.  Each number is computed
by the notebook's own code and never copied from the side it is compared with.

Not a Section 7 check and no C number; tolerance 1e-3 (Section 15.1).
"""
import csv
import os
import unittest

import _ctx
from src.attract import closed_form
from src.lqw import ArcGraph, torus2d
from test_notebook import TOL, results_of, run_notebook

NOTEBOOK = os.path.join(_ctx.ROOT, 'notebooks', 's2_explainer.ipynb')
F1_CSV = os.path.join(_ctx.ROOT, 'data', 'proc', 'f1.csv')


def regular_walk(L, beta):
    """The L x L torus marked at (L//2, L//2) at ell = beta d / N, as in the notebook."""
    G = torus2d(L)
    return ArcGraph(G, (L // 2, L // 2), beta * 4 / (L * L))


class TestS2Notebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(NOTEBOOK):
            raise AssertionError(f'{NOTEBOOK} does not exist: task S2b of '
                                 f'agent-spec.md Section 5 has not been done')
        cls.res = results_of(run_notebook(NOTEBOOK))

    def test_t1_formula(self):
        """The one-line formula for the +1 term gives closed_form's t1 (6x6 torus, beta = 1)."""
        self.assertAlmostEqual(self.res['t1_formula'], closed_form(regular_walk(6, 1.0))['t1'],
                               delta=TOL, msg='the formula for t1 in the notebook no longer '
                                              'agrees with src.attract.closed_form')

    def test_t3_dense(self):
        """The third term with Pi_rest built densely gives closed_form's shortcut (3x3 torus)."""
        self.assertAlmostEqual(self.res['t3_dense'], closed_form(regular_walk(3, 1.0))['t3'],
                               delta=TOL, msg='the dense t3 in the notebook no longer agrees '
                                              'with the trace-identity shortcut of closed_form')

    def test_plateau_by_hand(self):
        """The cube's beta = 1 plateau averaged by hand from data/raw/s2/ is the f1.csv value."""
        with open(F1_CSV) as fh:
            row = next(r for r in csv.DictReader(fh)
                       if r['graph'] == 'cube' and r['kind'] == 'mc' and float(r['beta']) == 1.0)
        self.assertAlmostEqual(self.res['cube_plateau_b1'], float(row['plateau']), delta=TOL,
                               msg='the notebook\'s hand average of the raw runs no longer '
                                   'gives the plateau in data/proc/f1.csv')


if __name__ == '__main__':
    unittest.main()
