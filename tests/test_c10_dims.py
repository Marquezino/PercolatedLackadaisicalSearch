"""C10: dim T- = |E| - d_w + 1 and dim T+ = the number of components of G - w,
on P4 under both markings, the 4-cycle, the 3x3 torus and the two-triangles graph.

Why it exists: it is the only check whose expected value is derived inside the
test rather than quoted -- dim T+ is computed as the number of connected
components of G - w, straight from the graph with networkx, by a route that
shares no code with the subspace construction it is checking.  (The other half,
dim T- = |E| - d_w + 1, is a literal formula, not an independent derivation.)
Both dimensions are what the constraint bookkeeping gets wrong: imposing
proportionality at the marked vertex as well, forgetting that "proportional"
includes the zero vector, or an SVD tolerance far enough off to lose or gain a
singular value all show up as a dimension off by one.  The markings are chosen so
that G - w is sometimes connected and sometimes not, which is what makes the
component count say anything.

If it goes red, T+ or T- has the wrong dimension, so t1, t2 and dim(rest) in the
closed form are all wrong, and T1's prediction column dim T+^2 + dim T-^2 + 1
would stop matching the fixed-point count.
"""
import unittest

import networkx as nx

import _ctx  # noqa: F401
from src.attract import trapped
from src.lqw import ArcGraph, cycle, path4, torus2d, two_triangles


def cases():
    g4 = path4()
    yield 'P4 marked 1', g4, 1, {v: g4.degree(v) / 4 for v in g4.nodes()}
    yield 'P4 marked 0', g4, 0, {v: g4.degree(v) / 4 for v in g4.nodes()}
    yield '4-cycle', cycle(4), 0, 0.5
    yield '3x3 torus', torus2d(3), (1, 1), 4 / 9
    gt = two_triangles()
    yield 'two triangles', gt, 6, {v: gt.degree(v) / 7 for v in gt.nodes()}


class TestC10Dimensions(unittest.TestCase):
    def test_dimensions(self):
        for name, G, marked, ell in cases():
            with self.subTest(name):
                A = ArcGraph(G, marked, ell)
                H = G.copy()
                H.remove_node(marked)
                self.assertEqual(trapped(A, -1).shape[1],
                                 A.E - int(A.deg[A.marked]) + 1)
                self.assertEqual(trapped(A, +1).shape[1],
                                 nx.number_connected_components(H))


if __name__ == '__main__':
    unittest.main()
