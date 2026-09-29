"""C1: U_K orthogonal for five random K on the 3x3 torus, to 1e-12.

Why it exists: one step must be an orthogonal map, and the cheapest ways to get
that wrong survive casual reading -- a coin built as 2|s><s| with |s> left
unnormalised, a coin normalised by d_v instead of d_v + ell_v, and a shift that
copies one arc onto its partner instead of swapping the two.  Each of those
leaks or creates norm, and this check is what notices.

If it goes red the walk is not a walk: the norm drifts, `run_mc` will start
raising on its norm guard, and every P_t, plateau and peak downstream is
meaningless.

What it cannot see: anything that is wrong but still orthogonal.  The order of
oracle, coin and shift is invisible here, since any composition of a permutation,
a reflection and a sign flip is orthogonal whatever the order; so is the choice
of marked vertex; and so is a shift that drags the loops around a cycle of its
own, which is a permutation like any other.  Only C4 sees the order.
"""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.lqw import ArcGraph, torus2d


class TestC1Unitarity(unittest.TestCase):
    def test_uk_orthogonal(self):
        A = ArcGraph(torus2d(3), (1, 1), 4 / 9)
        rng = np.random.default_rng(1)
        worst = 0.0
        for _ in range(5):
            K = rng.random(A.E) >= 0.5
            U = A.unitary(K)
            worst = max(worst, np.abs(U.T @ U - np.eye(A.D)).max())
        self.assertLess(worst, 1e-12)


if __name__ == '__main__':
    unittest.main()
