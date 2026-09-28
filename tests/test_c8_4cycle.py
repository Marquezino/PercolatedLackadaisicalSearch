"""C8: on the 4-cycle at beta = 1, T+ normalised to 1 on its eight arcs is
(1 on the eight arcs, sqrt(ell) = 0.70711 on the three unmarked loops,
-d_w/sqrt(ell) = -2.82843 on the marked loop), and the +1 term equals 9/49."""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.attract import closed_form, trapped
from src.lqw import ArcGraph, cycle

TOL = 1e-10


class TestC8FourCycle(unittest.TestCase):
    def setUp(self):
        self.A = ArcGraph(cycle(4), 0, 0.5)

    def test_tplus_vector(self):
        A = self.A
        Tp = trapped(A, +1)
        self.assertEqual(Tp.shape[1], 1)
        v = Tp[:, 0] / Tp[0, 0]

        expected = np.empty(A.D)
        expected[:2 * A.E] = 1.0
        expected[2 * A.E:] = np.sqrt(A.ell_v)
        expected[2 * A.E + A.marked] = -A.deg[A.marked] / np.sqrt(A.ell_v[A.marked])

        self.assertLess(np.abs(v - expected).max(), TOL)
        self.assertLess(abs(v[2 * A.E + 1] - 0.70711), 1e-5)
        self.assertLess(abs(v[2 * A.E + A.marked] + 2.82843), 1e-5)

    def test_first_term(self):
        self.assertLess(abs(closed_form(self.A)['t1'] - 9 / 49), TOL)


if __name__ == '__main__':
    unittest.main()
