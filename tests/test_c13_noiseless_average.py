"""C13: the noiseless time average two ways.  On the 16x16 torus at beta = 1,
P0bar from the eigenspaces of U_E (Section 6.5) equals the mean of the noiseless
P_t over its first 100000 steps, to 1e-4.  On the 4x4 torus at beta = 1, it
equals its T1 value 0.449523631468, to 1e-10.

Why it exists: P0bar is a reference line in F5 and the last column of T1, and
both come from one function, `noiseless_time_average`.  That function needs an
orthonormal basis of every eigenspace of U_E.  On the 16x16 torus the
eigenvalue -1 has multiplicity 509 and +1 has 255.  A general eigenvalue routine
may return nearly parallel eigenvectors inside such large eigenspaces, and the
eigenspaces built from them are then wrong: this is what `numpy.linalg.eig` did
before Section 6.5 moved to the Schur form (2026-11-01).  The first test compares
the eigenspace route with the plain definition of P0bar, the time average of
P_t, which shares no code with it beyond `ArcGraph`.  The second makes sure the
change of method did not move a number T1 already prints.

If the first goes red, the eigenspaces of U_E are wrong on large degenerate
graphs, and F5's P0bar line cannot be trusted.  If the second goes red, the
method changed T1's last column.

Where its numbers come from: the 1e-4 tolerance was set from the measured
convergence of the time average (off by 1e-3 after 6000 steps, by 9e-6 after
100000), so it is about ten times the observed gap.  0.449523631468 is T1's
value, computed by the earlier method.
"""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.attract import noiseless_time_average
from src.lqw import ArcGraph, torus2d

STEPS = 100000
T1_4X4_BETA1 = 0.449523631468   # data/proc/t1.csv, 4x4 torus, beta = 1, column Pbar0


class TestC13NoiselessAverage(unittest.TestCase):
    def test_eigenspaces_agree_with_the_time_average_on_the_16x16_torus(self):
        A = ArcGraph(torus2d(16), (8, 8), 4 / 256)
        all_intact = np.ones(A.E, dtype=bool)
        psi = A.psi0()
        total = 0.0
        for _ in range(STEPS):
            psi = A.step(psi, all_intact)
            total += A.success(psi)
        self.assertLess(abs(noiseless_time_average(A) - total / STEPS), 1e-4)

    def test_the_4x4_torus_keeps_its_t1_value(self):
        A = ArcGraph(torus2d(4), (2, 2), 4 / 16)
        self.assertAlmostEqual(noiseless_time_average(A), T1_4X4_BETA1, delta=1e-10)


if __name__ == '__main__':
    unittest.main()
