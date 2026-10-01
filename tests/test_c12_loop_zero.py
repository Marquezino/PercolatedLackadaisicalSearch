"""C12: the loop-failure channel at p_loop = 0 is the edge-only channel, to 1e-14.

Why it exists: the loop-failure channel is built by a different route from the
edge-only one -- expectations of the coin, then each vertex's diagonal block
overwritten, then the oracle and the edge factors -- and at p_loop = 0 the two
routes must land on the same matrix to the last bit.  That makes this the one
independent check the loop channel has, and Section 6.2.6 asks for it by name.
It catches a block overwritten with the wrong rows, the oracle or the shift
factors applied in the wrong place, and a p_loop that fails to switch the
loop-absent coin off entirely.

If it goes red, the loop channel's construction is wrong somewhere, and C11's
numbers -- the only other thing standing behind F2 -- are all that would be left.
"""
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
