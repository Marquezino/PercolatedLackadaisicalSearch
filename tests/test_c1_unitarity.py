"""C1: U_K orthogonal for five random K on the 3x3 torus, to 1e-12.

Why it exists: one step must be an orthogonal map, and the three cheapest ways to
get that wrong all survive casual reading -- a coin built as 2|s><s| with |s>
left unnormalised, a shift that copies one arc onto its partner instead of
swapping the two, and a loop dragged along by the shift.  Any of them leaks or
creates norm.

If it goes red the walk is not a walk: the norm drifts, `run_mc` will start
raising on its norm guard, and every P_t, plateau and peak downstream is
meaningless.

What it cannot see: the order of oracle, coin and shift, nor which vertex is
marked.  Any composition of a permutation, a reflection and a sign flip is
orthogonal, whatever the order.  Only C4 sees the order.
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
