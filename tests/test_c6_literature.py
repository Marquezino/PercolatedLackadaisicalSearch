"""C6 (literature control): with the oracle switched off and ell = 1 the counts of
Mares, Novotny, Stefanak, Jex (2022) are 1 + |E|^2 + 1 fixed points and 2|E|
(-1)-attractors: 326 and 36 on the 3x3 torus, 18 and 8 on a triangle with a pendant.

Why it exists: this is a literature control, and with C4 one of the two checks
whose expected values come from outside -- the attractor counts of Mares,
Novotny, Stefanak and Jex (2022) for the unmarked walk, 1 + |E|^2 + 1 fixed
points and 2|E| (-1)-attractors.  It exercises the whole attractor apparatus at
once: the generator set (U_E together with one broken edge at a time, which must
generate every U_K -- too few generators and the null space comes out too big),
the M+ and M- construction, and the eigenvalue cut that turns a null space into a
count.  The Section 3 oracle switch exists only so that this comparison can be
made; no artifact uses it.

If it goes red, the fixed-point column of T1 is not trustworthy -- and that
column is the only evidence in the whole register that the closed form's
assumption about the complement holds, since dim T+^2 + dim T-^2 + 1 matching the
count is exactly that evidence.
"""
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
