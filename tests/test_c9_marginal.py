"""C9: on the 3x3 torus at p = 0.3, starting from the basis vector of arc index 0,
the asymptotic state still moves from step to step while the vertex distribution
does not: after Phi^(2^16) the state differs by more than 1e-3 in Frobenius norm
between consecutive steps and the vertex distribution by less than 1e-10.

Why it exists: it justifies how the spec reads a long-time limit at all.  The
asymptotic state of the averaged channel is period-2 -- rho keeps alternating
forever -- while the vertex distribution, which is all P_t depends on, settles.
That is why "exact limit" in Section 3 means P at an even step and at an odd step,
both reported, rather than a single converged number.  Starting from a single arc
rather than psi0 is deliberate: a state with no symmetry left makes the
alternation visible instead of accidentally symmetric.  The check does not call
`success_from_vec` or `exact_limit` -- it extracts the diagonal and squares the
channel itself, on a state neither method would accept -- so it cannot catch a
regression inside them.  What it establishes is the premise both of them rest
on: that the vertex marginal settles while rho does not.

If it goes red, either the period-2 structure the spec assumes is not there -- in
which case reporting even and odd limits is not enough and the register's
P_exact column is ill-defined -- or the diagonal of rho is being read wrongly,
which would corrupt every exact number in T1.
"""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.lqw import ArcGraph, torus2d


class TestC9Marginal(unittest.TestCase):
    def test_state_moves_but_vertex_distribution_does_not(self):
        A = ArcGraph(torus2d(3), (1, 1), 4 / 9)
        Phi = A.channel_superop(0.3)

        psi = np.zeros(A.D)
        psi[0] = 1.0
        r = np.outer(psi, psi).ravel()
        M = Phi.copy()
        for _ in range(16):
            M = M @ M
        r = M @ r
        r2 = Phi @ r

        diag = np.arange(A.D) * A.D + np.arange(A.D)

        def vertex_dist(x):
            return np.bincount(A.arc_vertex, weights=x[diag], minlength=A.N)

        self.assertGreater(np.linalg.norm(r2 - r), 1e-3)
        self.assertLess(np.abs(vertex_dist(r2) - vertex_dist(r)).max(), 1e-10)


if __name__ == '__main__':
    unittest.main()
