"""C8: on the 4-cycle at beta = 1, T+ normalised to 1 on its eight arcs is
(1 on the eight arcs, sqrt(ell) = 0.70711 on the three unmarked loops,
-d_w/sqrt(ell) = -2.82843 on the marked loop), and the +1 term equals 9/49.

Why it exists: C10 fixes the dimensions of T+ and T-, but a subspace of the right
dimension can still be the wrong subspace.  This check pins the actual vector on
the smallest graph where it can be written down: the signs, and the two places
the loop weight enters (sqrt(ell) on the unmarked loops, -d_w/sqrt(ell) on the
marked one, from <s_w|psi_w> = 0).  A construction that puts ell where sqrt(ell)
belongs, or imposes orthogonality at the wrong vertex, has the right dimension
and the wrong answer.  The second assertion, t1 = 9/49, does the same for the
first term of the closed form.

If it goes red, which of the two methods failed says what is wrong.
`test_tplus_vector` is about `trapped`: the T+ basis itself, and with it the t1
column of T1 and the closed-form curves of F1.  `test_first_term` is about
`closed_form`: the vector can be right while the projection of rho0 onto it, or
the trace against Pi_w, is not.  Neither says anything about T-, which C10 and
C11 cover.

Where its numbers come from: they are Section 7 literals, though unusually for
this suite they are also derivable with pen and paper -- section 6 of
`notebooks/explainer.ipynb` derives the vector from the two defining conditions
and compares it with what `trapped` returns.
"""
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
