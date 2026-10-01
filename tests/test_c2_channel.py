"""C2: the exact channel is unital and trace preserving on the 4-cycle, to 1e-12.

Why it exists: the exact channel is assembled, not applied -- a Kronecker
product, then one row permutation per edge -- and the assembly is where the
mistakes are.  Being unital and trace preserving is what a mixture of unitary
conjugations cannot help being, so a Phi that fails either is not such a mixture
at all.  Two assembly errors of exactly that kind: the row permutation applied to
only one of the two vec indices, giving P (x) I where P (x) P is meant (unital
error 0.7 on the 4-cycle, against the 1e-12 asked here), and edge weights that do
not sum to one (error 1.1).

If it goes red, nothing computed from the channel means anything: the exact-limit
column of T1, C9's marginal, C11's loop limits.

What it cannot see: a great deal, because the property is so robust.  Not the
order of the three operators, nor which vertex is marked, nor p against 1 - p.
Not the vec convention either: for a conjugation by U the row-major and
column-major forms are the same matrix U (x) U.  And not a commuting edge factor
applied on the wrong side or applied twice -- both were measured at 2e-16 here,
i.e. passing -- since the result is still a convex mixture of unitary
conjugations.  That is why C1 and C2 together are weak evidence, and C4 is what
pins the construction down.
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
