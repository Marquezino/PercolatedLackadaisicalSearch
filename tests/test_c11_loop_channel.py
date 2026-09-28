"""C11: the loop-failure channel on the 3x3 and 4x4 tori at p = 0.3, p_loop = 0.1.
The fixed points number 1 + dim T_free^2 with dim T_free = 6 and 14; the exact
limits are 5/39 and 5/66, and are the same at p_loop = 0.02."""
import unittest

import _ctx  # noqa: F401
from src.attract import attractor_dims, generators, t_free
from src.lqw import ArcGraph, torus2d

TOL = 1e-10


class TestC11LoopChannel(unittest.TestCase):
    def check(self, L, ell, dim_free, limit):
        A = ArcGraph(torus2d(L), (L // 2, L // 2), ell)
        self.assertEqual(t_free(A).shape[1], dim_free)

        fixed, _ = attractor_dims(generators(A, loop=True), A.D, tol=1e-7)
        self.assertEqual(fixed, 1 + dim_free ** 2)

        for p_loop in (0.1, 0.02):
            even, odd = A.exact_limit(A.loop_channel_superop(0.3, p_loop))
            self.assertLess(abs(even - limit), TOL)
            self.assertLess(abs(odd - limit), TOL)

    def test_torus3(self):
        self.check(3, 4 / 9, 6, 5 / 39)

    def test_torus4(self):
        self.check(4, 4 / 16, 14, 5 / 66)


if __name__ == '__main__':
    unittest.main()
