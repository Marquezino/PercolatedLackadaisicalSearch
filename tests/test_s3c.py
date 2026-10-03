"""The two S3c checks: loop failures do not disturb the edge noise, and an
interrupted S2 write leaves nothing behind.

Why these tests exist.  F2 compares eight values of p_loop whose run r all use
the seed 12345 + r, so that run r sees the same broken edges at every point
and differences between points are not swamped by edge noise.  That only
holds if drawing the loop failures leaves the edge draws alone, which is why
they come from a second generator (agent-spec.md Section 3, *Random numbers*).
The first test runs the same walk twice, once with no loop failure at all and
once with p_loop > 0 so small that no loop can fail: the two must agree to the
last bit.  If it goes red, the loop draws have leaked back into the edge stream
-- the p_loop = 0 point of F2 again sees a different edge history from the
others -- or `run_mc` has stopped taking the loop generator it is given.

The second test is about resuming.  `scripts/run_s2.py` skips any raw file that
already exists, so a file cut short by an interrupted write would never be
redone and would poison `aggregate`.  `save` writes under a temporary name and
renames only when the write is complete, as `run_s3.py` does.  The test breaks a
write half-way and checks that no file appears under the final name.  If it
goes red, `save` writes in place again.

Not Section 7 checks; they carry no C number.
"""
import importlib.util
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import _ctx
from src.lqw import ArcGraph, torus2d


def load_run_s2():
    """Import scripts/run_s2.py as a module, without running it."""
    path = os.path.join(_ctx.ROOT, 'scripts', 'run_s2.py')
    spec = importlib.util.spec_from_file_location('run_s2', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestLoopStream(unittest.TestCase):
    def test_edge_history_does_not_depend_on_p_loop(self):
        """A run at p_loop = 1e-300 (no loop can fail: the smallest nonzero uniform
        draw is 2^-53) reproduces the p_loop = 0 run with the same seed exactly."""
        A = ArcGraph(torus2d(4), (2, 2), 4 / 16)
        without = A.run_mc(0.1, 300, np.random.default_rng(12345))
        with_loops = A.run_mc(0.1, 300, np.random.default_rng(12345), p_loop=1e-300,
                              rng_loop=np.random.default_rng([12345, 1]))
        self.assertTrue(np.array_equal(without, with_loops),
                        msg='drawing loop failures changed the edge history: the loop '
                            'draws are not coming from their own generator')

    def test_loop_failure_needs_its_generator(self):
        """p_loop > 0 without a loop generator is refused rather than silently drawn
        from the edge stream."""
        A = ArcGraph(torus2d(3), (1, 1), 4 / 9)
        with self.assertRaises(ValueError):
            A.run_mc(0.1, 10, np.random.default_rng(0), p_loop=0.1)


class TestAtomicSave(unittest.TestCase):
    def test_interrupted_s2_write_leaves_no_file(self):
        """A write that fails half-way leaves nothing under the final name."""
        run_s2 = load_run_s2()

        def broken(file, **arrays):
            with open(file if str(file).endswith('.npz') else str(file) + '.npz', 'wb') as fh:
                fh.write(b'half a file')
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'torus_b1_r0.npz')
            with mock.patch.object(run_s2.np, 'savez', broken):
                with self.assertRaises(KeyboardInterrupt):
                    run_s2.save(path, P_t=np.zeros(3))
            self.assertFalse(os.path.exists(path),
                             msg='an interrupted write left a truncated file under the '
                                 'final name, which a resumed run would skip')

    def test_s2_save_round_trip(self):
        """A complete write lands under the final name with its contents."""
        run_s2 = load_run_s2()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'torus_b1_r0.npz')
            run_s2.save(path, P_t=np.arange(3.0))
            with np.load(path) as f:
                self.assertTrue(np.array_equal(f['P_t'], np.arange(3.0)))
            self.assertEqual(os.listdir(tmp), ['torus_b1_r0.npz'])


if __name__ == '__main__':
    unittest.main()
