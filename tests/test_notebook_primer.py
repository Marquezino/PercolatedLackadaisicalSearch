"""The primer notebook still runs, and still agrees with src/.

Why this test exists: `notebooks/primer.ipynb` is the first notebook to read.  It
writes the walk the plain way -- the state space as one block per vertex, the coin
as one small reflection per block, a broken loop as one changed block, the trapped
state written down entry by entry -- and claims each of these agrees with `src/`.
This test keeps those claims true.

If it goes red, either the notebook no longer executes from a clean kernel, or one
of its plain-way numbers has drifted from `src.lqw` or `src.attract.closed_form`;
the assertion message says which.  Each number is computed by the notebook's own
code, never copied from the side it is compared with.

Not a Section 7 check and no C number; tolerance 1e-3 (Section 15).
"""
import os
import unittest

import networkx as nx
import numpy as np

import _ctx
from src.attract import closed_form
from src.lqw import ArcGraph, torus2d
from test_notebook import PENDANT_EDGES, PENDANT_MARKED, TOL, results_of, run_notebook

NOTEBOOK = os.path.join(_ctx.ROOT, 'notebooks', 'primer.ipynb')

# The instances the notebook works through, repeated here so that src/ can be
# asked the same questions independently.  They are stated in the notebook's
# prose as well; if they are changed there, change them here.
PENDANT_LOOP_ABSENT = 2      # the degree-3 vertex whose loop is absent in §6
TORUS_L = 8                  # the 8x8 torus at beta = 1, marked at (4, 4)
PEAK_STEPS = 100             # the noiseless peak is the largest P_t for t = 1..100


def pendant_walk():
    """The triangle with a pendant, ell_v = d_v / N, as in the notebook."""
    G = nx.Graph(PENDANT_EDGES)
    N = G.number_of_nodes()
    return ArcGraph(G, PENDANT_MARKED, {v: G.degree(v) / N for v in G.nodes()})


def torus_walk(L=TORUS_L):
    """The L x L torus at beta = 1 (ell = 4 / N), marked at (L//2, L//2)."""
    return ArcGraph(torus2d(L), (L // 2, L // 2), 4 / (L * L))


class TestPrimerNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(NOTEBOOK):
            raise AssertionError(f'{NOTEBOOK} does not exist: the primer notebook '
                                 f'of agent-spec.md Section 15 has not been written')
        cls.res = results_of(run_notebook(NOTEBOOK))

    def test_block_coin_with_loop_absent(self):
        """The notebook's coin on the triangle with a pendant, built block by block
        with the loop of vertex 2 absent, equals src's coin_matrix entry by entry.
        The notebook hands it over in src's index order (arcs by edge, then loops),
        so this also checks its translation between the two orders.  The whole
        matrix is compared, not a probability: a wrong block at one vertex, or a
        loop entry left in place, changes some entry by far more than 1e-3."""
        A = pendant_walk()
        present = np.ones(A.N, bool)
        present[PENDANT_LOOP_ABSENT] = False
        hand = np.array(self.res['coin_pendant_loop_absent'])
        self.assertEqual(hand.shape, (A.D, A.D),
                         msg='the notebook\'s pendant coin has the wrong size')
        diff = float(np.max(np.abs(hand - A.coin_matrix(present))))
        self.assertLess(diff, TOL,
                        msg=f'the notebook\'s block-by-block coin with a loop absent '
                            f'differs from src.lqw coin_matrix by {diff:.2e}')

    def test_trapped_state_term(self):
        """The trapped state the notebook writes down by hand on the 8x8 torus gives
        the first term t1 of src.attract.closed_form, computed from src's own basis.
        At 1e-3 this separates t1 (0.246) from the full plateau P (0.258)."""
        cf = closed_form(torus_walk())
        self.assertAlmostEqual(self.res['t1_hand'], cf['t1'], delta=TOL,
                               msg='the trapped state written by hand in the notebook '
                                   'no longer gives t1 of src.attract.closed_form')

    def test_noiseless_peak(self):
        """The notebook's own step, a loop over vertices and then over edges, gives
        the same noiseless peak on the 8x8 torus as src.lqw.ArcGraph.step."""
        A = torus_walk()
        psi = A.psi0()
        intact = np.ones(A.E, bool)
        peak = 0.0
        for _ in range(PEAK_STEPS):
            psi = A.step(psi, intact)
            peak = max(peak, A.success(psi))
        self.assertAlmostEqual(self.res['noiseless_peak'], peak, delta=TOL,
                               msg='the notebook\'s hand-written step no longer gives '
                                   'the noiseless peak of src.lqw.ArcGraph.step')


if __name__ == '__main__':
    unittest.main()
