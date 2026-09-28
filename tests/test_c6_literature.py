"""C6 (literature control): with the oracle switched off and ell = 1 the counts of
Mares, Novotny, Stefanak, Jex (2022) are 1 + |E|^2 + 1 fixed points and 2|E|
(-1)-attractors: 326 and 36 on the 3x3 torus, 18 and 8 on a triangle with a pendant."""
import unittest

import networkx as nx

import _ctx  # noqa: F401
from src.attract import attractor_dims, generators
from src.lqw import ArcGraph, torus2d


class TestC6Literature(unittest.TestCase):
    def counts(self, G, marked):
        A = ArcGraph(G, marked, 1.0, oracle_on=False)
        return attractor_dims(generators(A), A.D, tol=1e-7)

    def test_torus3(self):
        A = ArcGraph(torus2d(3), (1, 1), 1.0, oracle_on=False)
        self.assertEqual(self.counts(torus2d(3), (1, 1)),
                         (1 + A.E ** 2 + 1, 2 * A.E))
        self.assertEqual(self.counts(torus2d(3), (1, 1)), (326, 36))

    def test_triangle_with_pendant(self):
        G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
        self.assertEqual(self.counts(G, 0), (18, 8))


if __name__ == '__main__':
    unittest.main()
