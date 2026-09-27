"""C3 (invariance control): at p = 1 the shift is the identity and C R psi0 = psi0
up to the sign flip at w, so P_t = 1/N at every step, in both engines."""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.lqw import ArcGraph, cycle


class TestC3Invariance(unittest.TestCase):
    def setUp(self):
        self.A = ArcGraph(cycle(4), 0, 0.5)

    def test_monte_carlo(self):
        P = self.A.run_mc(1.0, 10, np.random.default_rng(12345))
        self.assertLess(np.abs(P - 1 / self.A.N).max(), 1e-14)

    def test_exact_channel(self):
        P = self.A.exact_dynamics(1.0, 6)
        self.assertLess(np.abs(P - 1 / self.A.N).max(), 1e-14)


if __name__ == '__main__':
    unittest.main()
