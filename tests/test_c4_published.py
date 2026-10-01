"""C4: match the published code (github.com/Marquezino/NoiseLackadaisicalQW, cloned
read-only into pubrepo/) step by step on the 16x16 torus with identical broken-link
masks: ell = 4/N, p = 0.05, 300 steps, one run, to 1e-12.

Why it exists: it replays the published implementation step by step on identical
broken-link masks, and it is the only check of any kind that can see the order of
oracle, coin and shift.  It is also one of the two whose expected values come
from outside this repository -- C6 is the other, from published attractor counts
-- and the only one that compares against an external implementation rather than
against published numbers.  C1 and C2 hold for any order, and at p = 1 psi0 is
already the coin's fixed point, so C3 cannot see it either.  It therefore also
pins every convention the two codes could disagree about: the arc indexing, the
direction of the flip-flop shift, where the loop weight enters the coin, and what
a broken link does.

If it goes red after a change to `src/`, this code has drifted from the published
model the paper's numbers come from, whatever the other eleven checks say.  If it
goes red on a fresh checkout, `pubrepo/` has not been cloned -- which is a
failure and not a skip, deliberately: a suite that passes with C4 absent has
verified no operator order at all.
"""
import os
import sys
import unittest

import numpy as np

import _ctx
from src.lqw import ArcGraph, torus2d

L = 16
N = L * L
STEPS = 300
P_BREAK = 0.05


class TestC4Published(unittest.TestCase):
    def test_identical_success_probabilities(self):
        # C4 is blocking and pubrepo/ is untracked, so a checkout that has not
        # cloned it must go red, not green-by-skip: C4 is the only check that can
        # see the order of oracle, coin and shift (C1 and C2 hold for any order,
        # and at p = 1 psi0 is already the coin's fixed point, so C3 cannot see it
        # either).  A skip here would pass the suite with that order unverified.
        self.assertTrue(
            os.path.isdir(_ctx.PUBREPO_SRC),
            'pubrepo/ is not cloned: clone github.com/Marquezino/NoiseLackadaisicalQW '
            'into pubrepo/ (agent-spec.md Section 7, C4). C4 cannot be skipped.')
        sys.path.insert(0, _ctx.PUBREPO_SRC)
        import noisylack as nl

        ell = 4 / N
        A = ArcGraph(torus2d(L), (L // 2, L // 2), ell)

        # Pre-draw the masks in the published (L, L, L, L) boolean format.
        mask_rng = np.random.default_rng(7)
        masks = []
        for _ in range(STEPS):
            adj = (mask_rng.random((N, N)) >= P_BREAK).astype(float)
            adj = np.tril(adj) + np.triu(adj.T, 1)
            masks.append(np.reshape(adj, (L, L, L, L)).astype(bool))

        it = iter(masks)
        original = nl.generate_adjacency
        try:
            nl.generate_adjacency = lambda L_, p_: next(it)
            published, _, _ = nl.experiment(L=L, num_steps=STEPS, ell=ell,
                                            bl_prob=P_BREAK, shots=1)
        finally:
            nl.generate_adjacency = original

        # The same masks, converted to this code's per-edge intact mask.
        psi = A.psi0()
        mine = np.empty(STEPS)
        for t in range(STEPS):
            adj = masks[t]
            intact = np.array([adj[A.nodes[a][0], A.nodes[a][1],
                                   A.nodes[b][0], A.nodes[b][1]]
                               for a, b in A.edges])
            psi = A.step(psi, intact)
            mine[t] = A.success(psi)

        self.assertLess(np.abs(mine - published).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()
