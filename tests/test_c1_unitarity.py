"""C1: U_K orthogonal for five random K on the 3x3 torus, to 1e-12."""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.lqw import ArcGraph, torus2d


class TestC1Unitarity(unittest.TestCase):
    def test_uk_orthogonal(self):
        A = ArcGraph(torus2d(3), (1, 1), 4 / 9)
        rng = np.random.default_rng(1)
        worst = 0.0
        for _ in range(5):
            K = rng.random(A.E) >= 0.5
            U = A.unitary(K)
            worst = max(worst, np.abs(U.T @ U - np.eye(A.D)).max())
        self.assertLess(worst, 1e-12)


if __name__ == '__main__':
    unittest.main()
