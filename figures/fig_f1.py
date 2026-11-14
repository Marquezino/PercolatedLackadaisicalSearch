"""F1: render data/proc/f1.csv as out/f1.pdf, with out/f1.provenance.txt.

The plateau against beta = ell N / d: Monte Carlo points with standard-error
bars and the exact closed-form curve on each lattice, and beta/(1+beta)^2.
Drawing only; the numbers come from scripts/run_s2.py.
"""
import csv
import glob
import os
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerErrorbar
import numpy as np

SRC = os.path.join('data', 'proc', 'f1.csv')
OUT = os.path.join('out', 'f1.pdf')
OUT_PROV = os.path.join('out', 'f1.provenance.txt')
LABELS = {'torus': r'$16\times16$ torus', 'cube': '10-cube'}
# The two lattices' points nearly coincide, which is the claim; different marker
# shapes keep the torus points from vanishing under the cube's.
MARKERS = {'torus': 's', 'cube': 'o'}


def column(rows, graph, kind, key):
    return np.array([float(r[key]) for r in rows if r['graph'] == graph and r['kind'] == kind])


def main():
    with open(SRC, newline='') as fh:
        rows = list(csv.DictReader(fh))

    fig, ax = plt.subplots()
    for graph in ('torus', 'cube'):
        ax.errorbar(column(rows, graph, 'mc', 'beta'), column(rows, graph, 'mc', 'plateau'),
                    yerr=column(rows, graph, 'mc', 'se'), fmt=MARKERS[graph],
                    label=f'{LABELS[graph]}, Monte Carlo')
        ax.plot(column(rows, graph, 'curve', 'beta'), column(rows, graph, 'curve', 'exact'),
                label=f'{LABELS[graph]}, closed form')
    beta = column(rows, 'torus', 'curve', 'beta')
    ax.plot(beta, beta / (1 + beta) ** 2, '--', label=r'$\beta/(1+\beta)^2$')
    ax.set_xscale('log')
    ax.set_xlim(1 / 8, 8)
    ax.set_xticks([1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8],
                  labels=['1/8', '1/4', '1/2', '1', '2', '4', '8'])
    ax.set_ylim(0, 0.3)
    ax.set_xlabel(r'$\beta = \ell N / d$ (dimensionless)')
    ax.set_ylabel('plateau success probability')
    # The bars are smaller than the markers; the default legend symbol would show one.
    ax.legend(loc='lower center', handler_map={ErrorbarContainer: HandlerErrorbar(yerr_size=0)})
    os.makedirs('out', exist_ok=True)
    fig.savefig(OUT)

    raw_commits = set()
    for path in glob.glob(os.path.join('data', 'raw', 's2', '*.npz')):
        with np.load(path) as f:
            raw_commits.add(str(f['commit']))
    head = subprocess.run(['git', 'describe', '--always', '--dirty', '--abbrev=40'],
                          capture_output=True, text=True).stdout.strip() or 'unknown'
    with open(OUT_PROV, 'w') as fh:
        fh.write('artifact: F1\n')
        fh.write('scripts: scripts/run_s2.py (compute), figures/fig_f1.py (render)\n')
        fh.write(f'data file: {SRC}, from data/raw/s2/\n')
        fh.write('Monte Carlo: p = 0.01, T = 6000, 8 runs per point, plateau = mean of '
                 'the last 600 steps, standard error over runs (ddof = 1)\n')
        fh.write('seeds: base 12345; run r of every point uses 12345 + r\n')
        fh.write('closed form: Section 6.3, 61 log-spaced beta in [1/8, 8] per lattice\n')
        fh.write(f'raw data computed at commit(s): {", ".join(sorted(raw_commits))}\n')
        fh.write(f'rendered at commit: {head}\n')
    print('wrote', OUT, OUT_PROV)


if __name__ == '__main__':
    main()
