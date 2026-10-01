"""C7: Monte Carlo against the closed form on the 4x4 torus, beta = 1, p = 0.1,
T = 20000, 8 runs: the plateau is within 3 standard errors of 0.283974, and the
standard error is below 2e-3.

Why it exists: it is the one place where the two independent routes to a
long-time number are made to meet on the same graph -- a 20000-step Monte Carlo
plateau against the closed form of `src/attract.py`, which share no code beyond
`ArcGraph`.  It catches a plateau taken over the wrong window, runs that are not
independent (a seeding bug: run r must use seed + r), a noise draw with the wrong
rate, and a closed form that happens to be right for the channel but not for the
dynamics the sweeps actually simulate.  Its second assertion, that the standard
error is below 2e-3, is what stops the first one from passing on a run too noisy
to say anything.

If it goes red with a small standard error, one of the two engines is wrong and F1
and F2 -- both Monte Carlo against a closed-form curve -- are measuring nothing.
If it goes red with a large one, the run is too short or the noise draw is wrong.

Where its number comes from: 0.283974 is a Section 7 literal produced by this
code and its frozen sibling in `verification-code/`, so this is internal
consistency between two engines, not external correctness.
"""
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
