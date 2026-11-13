"""The paper's two T1 tables are pieces of the full one, cell for cell.

Why this test exists.  The paper prints T1 in two pieces (agent-spec.md
Section 10, T1): out/t1_short.tex, the twelve regular rows with eight columns,
and out/t1_loop.tex, the two loop-failure rows with six columns, printed in
the self-loop section.  It points readers to data/proc/t1.csv for the rest.
The reader is told these are the same table with rows and columns left out,
so a number in either piece that differs from the full table -- a different
rounding, a shifted column, a loop-failure row read from the wrong field --
would be a misprint the reader cannot catch.

The test renders all tables from the same data file into a scratch folder
and checks, for each piece, that it has exactly its headers, in order, that
it has exactly its rows, and that every cell equals the cell of the same row
and column in the full table, so that no number sits under the wrong label.
It also checks two things about how the pieces read: no column is left
empty by a row it does not apply to, as dim T- was in the loop-failure rows
(the one placeholder "---" left is beta on the two graphs with per-vertex
loop weights, which have no single beta), and
the difference column is printed as a power of ten, $2.9\times10^{-12}$,
rather than as the program notation 2.9e-12.  If it goes red,
figures/tab_t1.py builds a piece from something other than the full table's
cells, or puts a row in the wrong piece.

Not a Section 7 check; it carries no C number.
"""
import importlib.util
import os
import re
import tempfile
import unittest

import _ctx

SHORT_FROM_FULL = [0, 4, 5, 6, 7, 8, 9, 11]   # full-table columns kept in the short table
SHORT_HEADERS = ['graph', r'$\beta$', r'$\dim T_+$', r'$\dim T_-$', r'$\dim\mathrm{Fix}$',
                 'predicted', r'$P_{\mathrm{closed}}$', r'$|\Delta P|$']

LOOP_FROM_FULL = [0, 5, 7, 8, 9, 11]          # full-table columns kept in the loop-failure table
LOOP_HEADERS = ['graph', r'$\dim T_{\mathrm{free}}$', r'$\dim\mathrm{Fix}$',
                'predicted', r'$P_{\mathrm{loop}}$', r'$|\Delta P|$']

#: the difference as the paper prints it, e.g. $2.9\times10^{-12}$
POWER_OF_TEN = re.compile(r'^\$\d\.\d\\times10\^\{-\d+\}\$$')


def load_tab_t1():
    """Import figures/tab_t1.py as a module, without running it."""
    path = os.path.join(_ctx.ROOT, 'figures', 'tab_t1.py')
    spec = importlib.util.spec_from_file_location('tab_t1', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_tex_rows(path):
    """Header and body rows of a generated tabular, each a list of cells."""
    with open(path) as fh:
        lines = [l.strip() for l in fh if l.strip().endswith('\\\\')]
    rows = [l[:-2].strip().split(' & ') for l in lines]
    return rows[0], rows[1:]


def is_loop_failure(row):
    """A full-table row is a loop-failure row when its graph name says so."""
    return 'loop failure' in row[0]


class TestT1Pieces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tab_t1 = load_tab_t1()
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(_ctx.ROOT)          # the data file is named relative to the repository root
            try:
                tab_t1.main(out_dir=tmp)
            finally:
                os.chdir(here)
            _, cls.full = read_tex_rows(os.path.join(tmp, 't1.tex'))
            cls.short_head, cls.short = read_tex_rows(os.path.join(tmp, 't1_short.tex'))
            cls.loop_head, cls.loop = read_tex_rows(os.path.join(tmp, 't1_loop.tex'))

    def test_full_table_keeps_all_fourteen_rows(self):
        self.assertEqual(len(self.full), 14)
        self.assertEqual(sum(is_loop_failure(r) for r in self.full), 2)

    def test_short_table_is_the_regular_rows_of_the_full_table(self):
        self.assertEqual(self.short_head, SHORT_HEADERS,
                         msg='the short table\'s headers changed or no longer label its columns in order')
        regular = [r for r in self.full if not is_loop_failure(r)]
        self.assertEqual(len(self.short), len(regular),
                         msg='the short table should hold the twelve rows without loop failures')
        for i, (s, f) in enumerate(zip(self.short, regular)):
            self.assertEqual(s, [f[j] for j in SHORT_FROM_FULL],
                             msg=f'row {i} of the short table differs from the full table')

    def test_loop_table_is_the_loop_failure_rows_of_the_full_table(self):
        self.assertEqual(self.loop_head, LOOP_HEADERS,
                         msg='the loop-failure table\'s headers changed or no longer label its columns in order')
        loop_rows = [r for r in self.full if is_loop_failure(r)]
        self.assertEqual(len(self.loop), len(loop_rows),
                         msg='the loop-failure table should hold the two loop-failure rows')
        for i, (s, f) in enumerate(zip(self.loop, loop_rows)):
            self.assertEqual(s, [f[j] for j in LOOP_FROM_FULL],
                             msg=f'row {i} of the loop-failure table differs from the full table')

    def test_printed_pieces_have_no_empty_cells(self):
        for row in self.loop:
            self.assertNotIn('---', row, msg=f'the loop-failure table has an empty cell in {row[0]}')
        for row in self.short:
            # column 1 is beta, which P4 and the two-triangles graph do not have
            self.assertNotIn('---', row[:1] + row[2:], msg=f'the short table has an empty cell in {row[0]}')

    def test_difference_is_printed_as_a_power_of_ten(self):
        for row in self.full:
            self.assertRegex(row[11], POWER_OF_TEN,
                             msg=f'the difference of {row[0]} is not printed as a power of ten')


if __name__ == '__main__':
    unittest.main()
