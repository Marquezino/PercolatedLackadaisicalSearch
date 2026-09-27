"""C12: the loop-failure channel at p_loop = 0 is the edge-only channel, to 1e-14."""
import unittest

import numpy as np

import _ctx  # noqa: F401
from src.lqw import ArcGraph, cycle, torus2d


class TestC12LoopZero(unittest.TestCase):
    def test_matches_edge_only_channel(self):
        for G, marked, ell in [(cycle(4), 0, 0.5), (torus2d(3), (1, 1), 4 / 9)]:
            with self.subTest(G.number_of_nodes()):
                A = ArcGraph(G, marked, ell)
                diff = np.abs(A.loop_channel_superop(0.3, 0.0)
                              - A.channel_superop(0.3)).max()
                self.assertLess(diff, 1e-14)


if __name__ == '__main__':
    unittest.main()
