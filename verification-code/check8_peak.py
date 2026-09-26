import sys, time; sys.path.insert(0,'.')
import numpy as np, networkx as nx
from lqw import *
t0=time.time(); rng = np.random.default_rng(2026)
L=16; N=L*L; A = ArcGraph(torus2d(L), (L//2,L//2), 4/N)
W = int(np.ceil(2*L*np.log2(N)))   # coherent window = 256 steps
print("coherent window steps:", W)
print("F2 re-measured with the spec estimator: peak = max over first W steps of the run-averaged P_t; SE by bootstrap over 8 runs")
for pl in [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]:
    runs = np.array([A.run_mc(0.01, 6000, rng, p_loop=pl) for _ in range(8)])
    avg = runs.mean(0); peak = avg[:W].max(); tpk = int(avg[:W].argmax())
    boots = [runs[rng.integers(0,8,8)].mean(0)[:W].max() for _ in range(200)]
    plat = runs[:, -600:].mean(1)
    print(f"  p_loop={pl:<7}: peak={peak:.4f} ± {np.std(boots):.4f} (at t={tpk})   plateau={plat.mean():.4f} ± {plat.std()/np.sqrt(8):.4f}", flush=True)
print("\nClosed form on the 16x16 torus (exact, p-free) near x=1, and argmax:")
xs = np.linspace(0.85, 1.15, 31); vals=[]
for x in xs:
    B = ArcGraph(torus2d(L), (L//2,L//2), x*4/N); vals.append(B.closed_form()['P'])
vals=np.array(vals); i=vals.argmax()
print(f"  P_inf(x=1)={vals[15]:.6f}; argmax x*={xs[i]:.3f}, P={vals[i]:.6f};  x=0.5: {ArcGraph(torus2d(L),(8,8),0.5*4/N).closed_form()['P']:.6f}; x=2: {ArcGraph(torus2d(L),(8,8),2*4/N).closed_form()['P']:.6f}")
g = nx.random_regular_graph(3, 6, seed=0); print("random_regular_graph(3,6,seed=0) connected:", nx.is_connected(g), list(g.edges()))
print("elapsed", time.time()-t0)
