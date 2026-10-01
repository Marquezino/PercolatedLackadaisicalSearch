"""C5: vertex transitivity -- the closed form on the 3x3 torus is the same for
marked (0, 0) and marked (1, 2), to 1e-12.

Why it exists: the 3x3 torus is vertex transitive, so nothing that depends on
which vertex is marked can be right.  The construction of T+ and T- goes through
the marked vertex twice, once to place the orthogonality constraint and once to
read P off its local components, and both places take the vertex as an index into
arrays built from `list(G.nodes())`.  Mixing a node label (a tuple, for a torus)
with that index, or masking the wrong components, changes the answer here and
nowhere obvious.

If it goes red, the subspace machinery depends on labelling, so T1's torus rows
and C7 -- everything computed at the marking (L//2, L//2) -- are accidents of
that choice rather than properties of the graph.
"""
import unittest

import _ctx  # noqa: F401
from src.attract import closed_form
from src.lqw import ArcGraph, torus2d


class TestC5Transitivity(unittest.TestCase):
    def test_closed_form_independent_of_marking(self):
        vals = [closed_form(ArcGraph(torus2d(3), wv, 4 / 9))['P']
                for wv in [(0, 0), (1, 2)]]
        self.assertLess(abs(vals[0] - vals[1]), 1e-12)


if __name__ == '__main__':
    unittest.main()
