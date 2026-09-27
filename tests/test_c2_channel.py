"""C2: the exact channel is unital and trace preserving on the 4-cycle, to 1e-12."""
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
