import sys, time; sys.path.insert(0,'.')
import numpy as np
from lqw import *
rng = np.random.default_rng(7); L=16; N=L*L; A = ArcGraph(torus2d(L), (L//2,L//2), 4/N); W=256
print("F2 with 32 runs per point; peak = max over first 256 steps of the run-averaged P_t; SE by bootstrap over runs")
for pl in [0, 1e-3, 1e-2, 0.1]:
    runs = np.array([A.run_mc(0.01, 6000, rng, p_loop=pl) for _ in range(32)])
    avg = runs.mean(0); peak = avg[:W].max()
    boots = [runs[rng.integers(0,32,32)].mean(0)[:W].max() for _ in range(300)]
    plat = runs[:, -600:].mean(1)
    print(f"  p_loop={pl:<6}: peak={peak:.4f} ± {np.std(boots):.4f}   plateau={plat.mean():.4f} ± {plat.std()/np.sqrt(32):.4f}", flush=True)
