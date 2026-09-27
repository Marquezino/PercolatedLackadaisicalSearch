"""C5: vertex transitivity -- the closed form on the 3x3 torus is the same for
marked (0, 0) and marked (1, 2), to 1e-12."""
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
