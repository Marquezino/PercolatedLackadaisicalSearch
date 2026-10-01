"""C3 (invariance control): at p = 1 the shift is the identity and C R psi0 = psi0
up to the sign flip at w, so P_t = 1/N at every step, in both engines.

Why it exists: this is a control, a limit whose answer is known without any of
this code.  At p = 1 every edge is broken, so the shift is the identity and the
walk cannot move; psi0 is built from the coin vectors, so C R returns it up to
the sign at w, and P_t must sit at 1/N forever.  It catches an inverted noise
convention (p read as the probability that an edge is intact, which would make
this case the noiseless walk instead), a shift that acts on broken edges, and an
oracle that flips a vertex's arcs but not its loop -- after which psi0 is no
longer the coin's fixed point and P_t drifts.  It is the only check both engines
must pass on the same instance, so it also ties the Monte Carlo and the channel
to each other.

If it goes red, the noise semantics or the oracle is wrong, and no long-time
number from either engine can be believed.

What it cannot see: the order of oracle and coin.  At p = 1 psi0 is already the
coin's fixed point, so both orderings give 1/N.
"""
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
