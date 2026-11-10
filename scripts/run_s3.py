"""S3: coherent peak and plateau against the loop-failure rate on the 16x16 torus,
Monte Carlo and the exact loop-failure limit, written to data/raw/s3/ and
aggregated into data/proc/f2.csv.

Monte Carlo (Section 4): beta = 1 (ell = 4/N), p = 0.01, 32 runs at each of the
eight p_loop; T = 30000 for p_loop >= 1e-3 and 6000 otherwise.  The five points
from 1e-4 to 1e-2 have not relaxed by then, so they are run again to about
2000 / p_loop steps, with the same seeds (S7).  Run r of every
point draws its edges from seed 12345 + r and its loop failures from a second
generator seeded [12345 + r, 1] (Section 3), so that run r sees the same broken
edges at every p_loop.  The plateau is the mean of P_t over the
last 10% of a run, with its standard error over the 32 runs.  The coherent peak
is the maximum over the first ceil(2 L log2 N) = 256 steps of the run-averaged
P_t; its uncertainty is the standard deviation of that maximum over 300
bootstrap resamples of the runs.  Each point's resampling uses its own
`default_rng(12345)`, so the result does not depend on the order of the points.

Exact loop-failure limit (Section 6.3): P_loop = (d_w+1)(1 - ||Pi_free psi0||^2)
/ (D - dim T_free), one evaluation, under a second.

Usage, from the repository root:

    python3 scripts/run_s3.py              all three parts, in order
    python3 scripts/run_s3.py mc           the 256 Monte Carlo runs (~2 min)
    python3 scripts/run_s3.py long         the 160 long runs of S7 (~50 min on 10 cores)
    python3 scripts/run_s3.py exact        the loop-failure limit
    python3 scripts/run_s3.py aggregate    data/raw/s3*/ -> data/proc/f2.csv

Every result goes to its own file in data/raw/s3/ or data/raw/s3long/, and a part skips any file
that already exists, so an interrupted run resumes where it stopped.  To redo a
result, delete its file.  `aggregate` reads those two directories only (Section 8).

Computing only; the figure is drawn by figures/fig_f2.py.
"""
import argparse
import csv
import math
from multiprocessing import Pool
import os
import socket
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.attract import loop_closed_form
from src.lqw import ArcGraph, tail_mean, torus2d

L = 16                   # Section 2, F2: the 16x16 torus
N = L * L
MARKED = (L // 2, L // 2)  # Section 3
BETA = 1.0               # Section 4 default; ell = beta d / N = 4/N
P = 0.01                 # Section 4: Monte Carlo noise rate
RUNS = 32                # Section 4: runs per point for F2
SEED = 12345             # Section 4: base seed; run r uses SEED + r
P_LOOPS = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]   # Section 4
WINDOW = math.ceil(2 * L * math.log2(N))                 # coherent window, 256
BOOT = 300               # Section 3: bootstrap resamples for the peak
ACCEPT_P_LOOP = 0.1      # Section 5, S3: this point must be within 3 SE of the exact limit
# Section 4, S7: run lengths of the long runs, shortest first
LONG_T = {1e-2: 200000, 3e-3: 667000, 1e-3: 2000000, 3e-4: 6667000, 1e-4: 20000000}
BLOCKS = 1000            # Section 5, S7: a long run stores this many block means
FIXED_STEPS = (5400, 6000)  # F2's fixed-time series: steps 5401 to 6000, every p_loop
JOBS = 10                # long runs computed at once, one process each

RAW = os.path.join('data', 'raw', 's3')
RAW_LONG = os.path.join('data', 'raw', 's3long')
OUT = os.path.join('data', 'proc', 'f2.csv')
EXACT = os.path.join(RAW, 'exact_loop.npz')


def steps(p_loop):
    """Section 4: T = 30000 for p_loop >= 1e-3, 6000 otherwise."""
    return 30000 if p_loop >= 1e-3 else 6000


def walk():
    """The ArcGraph of the 16x16 torus at beta = 1: ell = beta d / N."""
    G = torus2d(L)
    return ArcGraph(G, MARKED, BETA * G.degree(MARKED) / N)


def git_commit():
    """The commit the code ran at, with '-dirty' if src/ or scripts/ differ from it.
    `git describe --dirty` alone misses files git does not track yet, such as a
    new script, so `git status` is asked about those two directories as well."""
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], check=True,
                              capture_output=True, text=True).stdout.strip()
        changes = subprocess.run(['git', 'status', '--porcelain', '--', 'src', 'scripts'],
                                 check=True, capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return 'unknown'
    return head + '-dirty' if changes else head


def save(path, **arrays):
    """Write a compressed .npz to path, atomically: it is written under a temporary
    name and renamed only once complete.  The parts skip files that already exist,
    so a file truncated by an interrupted write would otherwise never be redone."""
    tmp = path[:-len('.npz')] + '.tmp.npz'   # np.savez adds .npz if it is missing
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def mc_path(p_loop, r):
    return os.path.join(RAW, f'ploop{p_loop:g}_r{r}.npz')


def run_mc():
    """The 256 Monte Carlo runs: eight p_loop, 32 runs each."""
    commit, host = git_commit(), socket.gethostname()
    A = walk()
    for p_loop in P_LOOPS:
        T = steps(p_loop)
        for r in range(RUNS):
            path = mc_path(p_loop, r)
            if os.path.exists(path):
                continue
            t0 = time.time()
            # edges from SEED + r, loops from their own generator (Section 3), so
            # that run r sees the same broken edges at every p_loop
            P_t = A.run_mc(P, T, np.random.default_rng(SEED + r), p_loop=p_loop,
                           rng_loop=np.random.default_rng([SEED + r, 1]))
            save(path, P_t=P_t, graph='torus16', beta=BETA, ell=A.ell_v[0], p=P,
                 p_loop=p_loop, T=T, run=r, seed=SEED + r, commit=commit, host=host)
            print(f'p_loop={p_loop:g} run {r}: plateau={tail_mean(P_t):.5f}'
                  f'  [{time.time() - t0:.1f}s]', flush=True)


def long_path(p_loop, r):
    return os.path.join(RAW_LONG, f'ploop{p_loop:g}_r{r}.npz')


def block_means(P_t):
    """The means of P_t over BLOCKS equal consecutive blocks; len(P_t) must divide
    evenly.  The last tenth of the blocks is then exactly the last 10% of the steps."""
    return P_t.reshape(BLOCKS, -1).mean(axis=1)


def one_long_run(job):
    """One long run, in its own process; returns the line to print."""
    p_loop, T, r, commit, host = job
    t0 = time.time()
    A = walk()
    P_t = A.run_mc(P, T, np.random.default_rng(SEED + r), p_loop=p_loop,
                   rng_loop=np.random.default_rng([SEED + r, 1]))
    blocks = block_means(P_t)
    save(long_path(p_loop, r), head=P_t[:WINDOW], blocks=blocks, graph='torus16', beta=BETA,
         ell=A.ell_v[0], p=P, p_loop=p_loop, T=T, run=r, seed=SEED + r,
         commit=commit, host=host)
    return (f'p_loop={p_loop:g} run {r}: plateau={blocks[-BLOCKS // 10:].mean():.5f}'
            f'  [{time.time() - t0:.1f}s]')


def run_long():
    """The 160 long runs of S7: five p_loop, 32 runs each, shortest first.  Each run
    has its own seeds and its own file, so running them at once changes no number."""
    commit, host = git_commit(), socket.gethostname()
    os.makedirs(RAW_LONG, exist_ok=True)
    jobs = [(p_loop, T, r, commit, host) for p_loop, T in LONG_T.items() for r in range(RUNS)
            if not os.path.exists(long_path(p_loop, r))]
    with Pool(JOBS) as pool:
        for line in pool.imap_unordered(one_long_run, jobs):
            print(line, flush=True)


def load_point(p_loop):
    """One point of F2 from the raw files: the (RUNS, *) array that holds at least
    the coherent window, the plateau of each run, and T."""
    if p_loop in LONG_T:
        heads, plateaus = [], []
        for r in range(RUNS):
            with np.load(long_path(p_loop, r)) as f:
                heads.append(f['head'])
                plateaus.append(float(f['blocks'][-BLOCKS // 10:].mean()))
        return np.array(heads), plateaus, LONG_T[p_loop]
    runs = []
    for r in range(RUNS):
        with np.load(mc_path(p_loop, r)) as f:
            runs.append(f['P_t'])
    runs = np.array(runs)
    return runs, [tail_mean(P_t) for P_t in runs], runs.shape[1]


def fixed_time_plateau(p_loop):
    """The mean of P_t over FIXED_STEPS, from the S3 runs, and its standard error."""
    first, last = FIXED_STEPS
    means = []
    for r in range(RUNS):
        with np.load(mc_path(p_loop, r)) as f:
            means.append(float(f['P_t'][first:last].mean()))
    return float(np.mean(means)), float(np.std(means, ddof=1) / np.sqrt(RUNS))


def run_exact():
    """The loop-failure limit of the 16x16 torus."""
    if os.path.exists(EXACT):
        return
    lf = loop_closed_form(walk())
    save(EXACT, P=lf['P'], dimTfree=lf['dimTfree'], overlap=lf['overlap'],
         graph='torus16', beta=BETA, commit=git_commit(), host=socket.gethostname())
    print(f'exact loop-failure limit: P_loop={lf["P"]:.6f}, dim T_free={lf["dimTfree"]}')


def peak_with_error(runs):
    """Coherent peak of a (RUNS, T) array of P_t, and its bootstrap uncertainty:
    the maximum over the window of the run-averaged P_t, recomputed on BOOT
    resamples of the runs drawn with replacement."""
    head = runs[:, :WINDOW]
    peak = float(head.mean(axis=0).max())
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(runs), len(runs))
        boots.append(head[pick].mean(axis=0).max())
    return peak, float(np.std(boots))


def aggregate():
    """data/raw/s3/ and data/raw/s3long/ -> data/proc/f2.csv.  One row per p_loop: coherent peak and
    its bootstrap error, plateau and its standard error, the plateau at fixed
    time and its standard error; the exact loop-failure
    limit and the uniform level 1/N on every row, for the figure's reference lines."""
    with np.load(EXACT) as f:
        exact = float(f['P'])
    rows = []
    for p_loop in P_LOOPS:
        runs, plateaus, T = load_point(p_loop)
        peak, peak_se = peak_with_error(runs)
        plateau = float(np.mean(plateaus))
        se = float(np.std(plateaus, ddof=1) / np.sqrt(RUNS))
        fixed_t, fixed_t_se = fixed_time_plateau(p_loop)
        rows.append(dict(p_loop=p_loop, T=T, runs=RUNS, peak=peak,
                         peak_se=peak_se, plateau=plateau, plateau_se=se,
                         fixed_t=fixed_t, fixed_t_se=fixed_t_se,
                         exact_loop=exact, uniform=1 / N))
        print(f'p_loop={p_loop:<6g} T={T:<7d} peak={peak:.4f} +- {peak_se:.4f}'
              f'  plateau={plateau:.5f} +- {se:.5f}')

    # The S3 acceptance test: the p_loop = 0.1 plateau within 3 SE of the exact
    # limit.  If it fails, f2.csv is not written and the script exits with an
    # error, so that `make f2` stops instead of drawing a figure that fails the task.
    row = next(r for r in rows if r['p_loop'] == ACCEPT_P_LOOP)
    z = (row['plateau'] - exact) / row['plateau_se']
    print(f'p_loop={ACCEPT_P_LOOP:g}: plateau={row["plateau"]:.6f} +- {row["plateau_se"]:.6f}'
          f'  exact={exact:.6f}  z={z:+.2f}')
    if abs(z) > 3:
        if os.path.exists(OUT):
            os.remove(OUT)
        sys.exit(f'S3 acceptance failed: {OUT} not written')

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('wrote', OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', nargs='?', default='all',
                    choices=['all', 'mc', 'long', 'exact', 'aggregate'])
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)

    if args.part in ('all', 'mc'):
        run_mc()
    if args.part in ('all', 'long'):
        run_long()
    if args.part in ('all', 'exact'):
        run_exact()
    if args.part in ('all', 'aggregate'):
        aggregate()


if __name__ == '__main__':
    main()
