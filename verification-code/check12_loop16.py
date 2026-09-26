import sys, time; sys.path.insert(0,'.')
import numpy as np
from lqw import *
t0=time.time(); L=16; N=L*L; A = ArcGraph(torus2d(L), (L//2,L//2), 4/N); D=A.D
Tm = A.trapped(-1)
Cst = np.vstack([Tm[2*A.E:,:], Tm[A.marked_mask,:]]); u,s,vt = np.linalg.svd(Cst); rank=int(np.sum(s>1e-10)); m = Tm.shape[1]-rank
pred = (int(A.deg[A.marked])+1)/(D-m)
print(f"16x16 torus: D={D}, dim T-={Tm.shape[1]}, loop-free trapped states avoiding w: m={m} (formula |E|-N+1-(d_w-1)={A.E-N+1-3}), predicted loop-failure limit (d_w+1)/(D-m)={pred:.6f}, uniform={1/N:.6f}")
rng=np.random.default_rng(11)
for T in [6000, 30000]:
    runs = np.array([A.run_mc(0.01, T, rng, p_loop=0.1) for _ in range(8)])
    k = T//10; tail = runs[:, -k:].mean(1)
    seg = [runs[:, T*i//5:T*(i+1)//5].mean() for i in range(5)]
    print(f"  MC p=0.01, p_loop=0.1, T={T}: tail mean {tail.mean():.5f} ± {tail.std()/np.sqrt(8):.5f}; fifths of the run: {np.round(seg,5)}", flush=True)
runs = np.array([A.run_mc(0.3, 30000, rng, p_loop=0.1) for _ in range(8)]); tail = runs[:, -3000:].mean(1)
print(f"  MC p=0.3, p_loop=0.1, T=30000: tail mean {tail.mean():.5f} ± {tail.std()/np.sqrt(8):.5f}")
print("elapsed", time.time()-t0)
