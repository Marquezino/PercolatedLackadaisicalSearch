"""C7: Monte Carlo against the closed form on the 4x4 torus, beta = 1, p = 0.1,
T = 20000, 8 runs: the plateau is within 3 standard errors of 0.283974, and the
standard error is below 2e-3."""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.attract import closed_form
from src.lqw import ArcGraph, tail_mean, torus2d

EXPECTED = 0.283974
SEED = 12345
RUNS = 8
T = 20000


class TestC7MonteCarlo(unittest.TestCase):
    def test_plateau_matches_closed_form(self):
        A = ArcGraph(torus2d(4), (2, 2), 4 / 16)
        self.assertAlmostEqual(closed_form(A)['P'], EXPECTED, places=6)

        plateaus = np.array([
            tail_mean(A.run_mc(0.1, T, np.random.default_rng(SEED + r)))
            for r in range(RUNS)])
        se = plateaus.std(ddof=1) / np.sqrt(RUNS)
        self.assertLess(se, 2e-3)
        self.assertLess(abs(plateaus.mean() - EXPECTED), 3 * se)


if __name__ == '__main__':
    unittest.main()
