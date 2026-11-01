"""The short T1 table is a column subset of the full one, cell for cell.

Why this test exists.  The paper prints a narrow version of T1,
out/t1_short.tex, and points readers to data/proc/t1.csv for the rest
(agent-spec.md Section 10, T1).  The reader is told the two are the same
table with columns left out, so a number in the short table that differs
from the full table -- a different rounding, a shifted column, a loop-failure
row read from the wrong field -- would be a misprint the reader cannot catch.
The test renders both tables from the same data file into a scratch folder
and checks that the short one has exactly its eight headers, in order, and
that every cell equals the cell of the same row and column in the full one,
so that no number sits under the wrong label.  If it goes
red, figures/tab_t1.py builds the short table from something other than the
full table's cells.

Not a Section 7 check; it carries no C number.
"""
import importlib.util
import os
import tempfile
import unittest

import _ctx

SHORT_FROM_FULL = [0, 4, 5, 6, 7, 8, 9, 11]   # full-table columns kept in the short one
SHORT_HEADERS = ['graph', r'$\beta$', r'$\dim T_+$', r'$\dim T_-$', r'$\dim\mathrm{Fix}$',
                 'predicted', r'$P_{\mathrm{closed}}$', r'$|\Delta P|$']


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


class TestShortTable(unittest.TestCase):
    def test_short_table_is_a_column_subset_of_the_full_table(self):
        tab_t1 = load_tab_t1()
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(_ctx.ROOT)          # the data file is named relative to the repository root
            try:
                tab_t1.main(out_dir=tmp)
            finally:
                os.chdir(here)
            full_head, full = read_tex_rows(os.path.join(tmp, 't1.tex'))
            short_head, short = read_tex_rows(os.path.join(tmp, 't1_short.tex'))

        self.assertEqual(short_head, SHORT_HEADERS,
                         msg='the short table\'s headers changed or no longer label its columns in order')
        self.assertEqual(len(short), len(full), msg='the short table lost or gained rows')
        for i, (s, f) in enumerate(zip(short, full)):
            self.assertEqual(s, [f[j] for j in SHORT_FROM_FULL],
                             msg=f'row {i} of the short table differs from the full table')


if __name__ == '__main__':
    unittest.main()
