"""C2: the exact channel is unital and trace preserving on the 4-cycle, to 1e-12.

Why it exists: the exact channel is assembled, not applied -- a Kronecker
product, then one row permutation per edge -- and the assembly is where the
mistakes are.  Being unital and trace preserving is what a mixture of unitary
conjugations cannot help being, so a Phi that fails either is not a mixture of
unitaries at all: the vec convention is column-major where the code assumes
row-major, an edge factor multiplies on the wrong side, a factor is applied
twice, or the weights do not sum to one.

If it goes red, nothing computed from the channel means anything: the exact-limit
column of T1, C9's marginal, C11's loop limits.

What it cannot see: like C1, the order of the three operators or which vertex is
marked -- and also not p against 1 - p, since any convex mixture of unitary
conjugations is unital and trace preserving whatever the weights.
"""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.lqw import ArcGraph, cycle


class TestC2Channel(unittest.TestCase):
    def setUp(self):
        self.A = ArcGraph(cycle(4), 0, 0.5)
        self.Phi = self.A.channel_superop(0.3)
        self.vI = np.eye(self.A.D).ravel()

    def test_unital(self):
        self.assertLess(np.abs(self.Phi @ self.vI - self.vI).max(), 1e-12)

    def test_trace_preserving(self):
        self.assertLess(np.abs(self.vI @ self.Phi - self.vI).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()
