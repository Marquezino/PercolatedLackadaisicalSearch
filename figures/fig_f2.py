"""F2: render data/proc/f2.csv as out/f2.pdf, with out/f2.provenance.txt.

Coherent peak, plateau at fixed time and relaxed plateau against the loop-failure rate p_loop on the 16x16
torus, with the uniform level 1/N and the exact loop-failure limit.
Drawing only; the numbers come from scripts/run_s3.py.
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

SRC = os.path.join('data', 'proc', 'f2.csv')
OUT = os.path.join('out', 'f2.pdf')
OUT_PROV = os.path.join('out', 'f2.provenance.txt')
# p_loop = 0 has no place on a log axis; it is drawn at this x, below the
# smallest nonzero p_loop (1e-4), and its tick is labelled "0".
ZERO_AT = 3e-5


def main():
    with open(SRC, newline='') as fh:
        rows = list(csv.DictReader(fh))
    p_loop = np.array([float(r['p_loop']) for r in rows])
    x = np.where(p_loop == 0, ZERO_AT, p_loop)

    def col(key):
        return np.array([float(r[key]) for r in rows])

    fig, ax = plt.subplots()
    ax.errorbar(x, col('peak'), yerr=col('peak_se'), fmt='o',
                label='coherent peak')
    ax.errorbar(x, col('fixed_t'), yerr=col('fixed_t_se'), fmt='^',
                label=r'plateau at fixed time, $t \approx 6000$')
    ax.errorbar(x, col('plateau'), yerr=col('plateau_se'), fmt='s',
                label='plateau, relaxed')
    ax.axhline(col('uniform')[0], linestyle=':', color='gray', label='uniform level 1/256')
    ax.axhline(col('exact_loop')[0], linestyle='--', color='black',
               label=r'loop-failure limit $P_{\mathrm{loop}}$')
    ax.set_xscale('log')
    ax.set_xlim(2e-5, 0.15)
    ax.set_xticks([ZERO_AT, 1e-4, 1e-3, 1e-2, 1e-1],
                  labels=['0', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$'])
    ax.minorticks_off()
    # Log scale: on a linear 0-0.8 axis the two reference lines, near 0.004,
    # merge with the horizontal axis.
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 1)
    ax.set_xlabel(r'loop-failure rate $p_{\mathrm{loop}}$ (per vertex per step)')
    ax.set_ylabel('success probability')
    # The bars are smaller than the markers; the default legend symbol would show one.
    ax.legend(loc='center left', handler_map={ErrorbarContainer: HandlerErrorbar(yerr_size=0)})
    os.makedirs('out', exist_ok=True)
    fig.savefig(OUT)

    raw_commits = set()
    for path in glob.glob(os.path.join('data', 'raw', 's3*', '*.npz')):
        with np.load(path) as f:
            raw_commits.add(str(f['commit']))
    head = subprocess.run(['git', 'describe', '--always', '--dirty', '--abbrev=40'],
                          capture_output=True, text=True).stdout.strip() or 'unknown'
    with open(OUT_PROV, 'w') as fh:
        fh.write('artifact: F2\n')
        fh.write('scripts: scripts/run_s3.py (compute), figures/fig_f2.py (render)\n')
        fh.write(f'data file: {SRC}, from data/raw/s3/ and data/raw/s3long/\n')
        fh.write('Monte Carlo: 16x16 torus, beta = 1, p = 0.01, 32 runs per point, '
                 'T = 6000 at p_loop = 0, 30000 at 0.03 and 0.1, '
                 'about 2000/p_loop from 1e-4 to 1e-2\n')
        fh.write('plateau = mean of the last 10% of steps, standard error over runs (ddof = 1)\n')
        fh.write('plateau at fixed time = mean of steps 5401 to 6000 of the data/raw/s3/ runs, '
                 'every p_loop, standard error over runs (ddof = 1)\n')
        fh.write('coherent peak = max over the first 256 steps of the run-averaged P_t; '
                 'error = std over 300 bootstrap resamples of the runs, default_rng(12345) per point\n')
        fh.write('seeds: base 12345; run r of every point draws its edges from 12345 + r '
                 'and its loop failures from [12345 + r, 1]\n')
        fh.write('loop-failure limit: closed form of Section 6.3, a conjecture in the paper\n')
        fh.write(f'raw data computed at commit(s): {", ".join(sorted(raw_commits))}\n')
        fh.write(f'rendered at commit: {head}\n')
    print('wrote', OUT, OUT_PROV)


if __name__ == '__main__':
    main()
