"""The explainer notebook still runs, and still agrees with src/.

Why this test exists: `notebooks/explainer.ipynb` is documentation, and
documentation rots silently.  It recomputes the model the slow, obvious way --
one Monte Carlo step vertex by vertex, the averaged channel as the plain sum
over all 2^|E| broken-link configurations -- and claims those agree with the
fast code in `src/`.  Nothing but this test keeps that claim true: change an
index convention, the operator order or the coin in `src/lqw.py` and the
notebook's prose would go on asserting agreement it no longer has, which is
worse than no explanation at all.

If it goes red, one of two things is wrong.  Either the notebook no longer
executes top to bottom from a clean kernel (a missing import, a renamed
function, a cell that depends on state left by a cell above it that was since
moved), or it executes but its hand-written twin of `src/` has drifted from
`src/`.  The assertion messages below say which.

Each of the three numbers it reads back is produced by the notebook's own slow
code -- the explicit vertex-by-vertex step, the brute-force channel, the
hand-written T+ vector -- and never copied from the `src/` function it is
compared against.  That is what makes the comparison capable of failing: a
regression inside `src/` moves one side only.

This is NOT one of the Section 7 checks: it carries no C number, and Section 7's
"no number is believed while any test is red" does not rest on it.  It compares
the notebook against `src/` at 1e-3, the tolerance Section 15 fixes for it --
deliberately loose, because the notebook is allowed to simplify.
"""
import json
import os
import sys
import unittest

import networkx as nx
import numpy as np

import _ctx
from src.attract import closed_form
from src.lqw import ArcGraph, cycle

NOTEBOOK = os.path.join(_ctx.ROOT, 'notebooks', 'explainer.ipynb')

#: Section 15: the notebook agrees with src/ to 1e-3, no more.
TOL = 1e-3

#: The marker the notebook's last cell prints its numbers behind.
MARKER = 'NOTEBOOK-RESULTS '

# The instances the notebook works through, repeated here so that src/ can be
# asked the same questions independently.  They are stated in the notebook's
# prose as well; if they are changed there, change them here.
PENDANT_EDGES = [(0, 1), (1, 2), (2, 0), (2, 3)]    # the triangle with a pendant of C6
PENDANT_MARKED = 2                                  # the degree-3 cut vertex
PENDANT_INTACT = [True, False, True, True]          # edge 1 broken, the rest whole
CYCLE_ELL = 0.5                                     # beta = 1 on the 4-cycle: ell = beta d / N
CHANNEL_P = 0.3                                     # the exact-channel noise rate of Section 4


def run_notebook(path=NOTEBOOK):
    """Execute a notebook from a clean kernel; return the executed nbformat node.
    The S2 and S3 notebook checks call it with their own path."""
    import nbformat
    from jupyter_client.manager import KernelManager
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    # The installed 'python3' kernelspec launches a bare `python` found on PATH,
    # which under `make test PYTHON=.venv/bin/python3` is not the interpreter
    # running this test and need not have numpy at all.  Point it at ourselves.
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(
        nb, km=km, timeout=600,
        resources={'metadata': {'path': os.path.dirname(path)}})
    client.execute()
    return nb


def results_of(nb):
    """The dict the notebook's last cell prints behind MARKER."""
    for cell in reversed(nb.cells):
        for out in cell.get('outputs', []):
            for line in out.get('text', '').splitlines():
                if line.startswith(MARKER):
                    return json.loads(line[len(MARKER):])
    raise AssertionError(f'no cell printed {MARKER!r}: the notebook ran but did '
                         f'not report its numbers')


class TestNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(NOTEBOOK):
            raise AssertionError(f'{NOTEBOOK} does not exist: task S1b of '
                                 f'agent-spec.md Section 5 has not been done')
        cls.res = results_of(run_notebook())

    def test_monte_carlo_step(self):
        """The notebook's explicit vertex-by-vertex step agrees with A.step."""
        G = nx.Graph(PENDANT_EDGES)
        A = ArcGraph(G, PENDANT_MARKED,
                     {v: G.degree(v) / G.number_of_nodes() for v in G.nodes()})
        psi = A.step(A.psi0(), np.array(PENDANT_INTACT))
        self.assertAlmostEqual(self.res['step_P'], A.success(psi), delta=TOL,
                               msg='the notebook\'s hand-written step no longer '
                                   'agrees with src.lqw.ArcGraph.step')

    def test_naive_channel_limit(self):
        """The notebook's sum over all 2^|E| configurations agrees with the
        edge-by-edge channel of src/."""
        A = ArcGraph(cycle(4), 0, CYCLE_ELL)
        even, _ = A.exact_limit(A.channel_superop(CHANNEL_P))
        self.assertAlmostEqual(self.res['channel_limit'], even, delta=TOL,
                               msg='the notebook\'s brute-force averaged channel no '
                                   'longer agrees with src.lqw.channel_superop')

    def test_closed_form(self):
        """The notebook's hand-written T+ vector gives src.attract's first term,
        and its brute-force channel limit lands on src.attract's closed form."""
        A = ArcGraph(cycle(4), 0, CYCLE_ELL)
        cf = closed_form(A)
        self.assertAlmostEqual(self.res['t1_hand'], cf['t1'], delta=TOL,
                               msg='the T+ vector the notebook writes down by hand no '
                                   'longer gives the first term src.attract.closed_form '
                                   'computes from its own basis')
        # the two independent routes to the same number: the notebook's sum over all
        # 2^|E| configurations, against the closed form of src/ -- no shared code
        self.assertAlmostEqual(self.res['channel_limit'], cf['P'], delta=TOL,
                               msg='the notebook\'s brute-force channel limit no longer '
                                   'agrees with src.attract.closed_form')


if __name__ == '__main__':
    unittest.main()
