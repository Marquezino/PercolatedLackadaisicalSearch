import sys, time, json
import numpy as np
sys.path.insert(0, '.')
from lqw import *
rng = np.random.default_rng(42)
t0 = time.time()
out = {}
def hdr(s): print(f"\n=== {s} ===  [{time.time()-t0:.0f}s]", flush=True)

def plateau(A, p, T, shots, p_loop=0.0):
    vals = []; peaks = []
    for s in range(shots):
        P = A.run_mc(p, T, rng, p_loop=p_loop)
        vals.append(tail_mean(P)); peaks.append(P.max())
    return float(np.mean(vals)), float(np.std(vals) / np.sqrt(shots)), float(np.mean(peaks))

hdr("M0 control: MC vs exact channel on 4x4 torus, ell=1/4, p=0.1, T=20000, 8 shots (expect exact 0.2842 per notes; MC within ~1e-3)")
A = ArcGraph(torus2d(4), (2, 2), 4 / 16)
cf = A.closed_form()
m, se, pk = plateau(A, 0.1, 20000, 8)
print(f"closed form {cf['P']:.6f}   MC tail mean {m:.5f} ± {se:.5f}")
out['M0'] = dict(closed=cf['P'], mc=m, se=se)

hdr("M1 1/d table at ell = d/N, p=0.01, T=6000, 4 shots (notes: all ~0.25)")
lat = [("cycle 64", cycle(64), 0), ("torus 16^2", torus2d(16), (8, 8)), ("triangular 16^2", triangular_torus(16), (8, 8)),
       ("cubic 8^3", torus3d(8), (4, 4, 4)), ("king 16^2", king_torus(16), (8, 8)), ("hypercube 8", hypercube(8), tuple([0] * 8)),
       ("hypercube 10", hypercube(10), tuple([0] * 10))]
out['M1'] = {}
for name, G, wv in lat:
    d = G.degree(wv); N = G.number_of_nodes()
    A = ArcGraph(G, wv, d / N)
    m, se, pk = plateau(A, 0.01, 6000, 4)
    print(f"{name:16s} d={d:2d} N={N:5d} plateau={m:.4f} ± {se:.4f}  1/d={1/d:.3f}  peak={pk:.3f}", flush=True)
    out['M1'][name] = dict(d=d, N=N, plateau=m, se=se, peak=pk)

hdr("M2 x-collapse: torus 16^2 and hypercube 10, T=6000, 4 shots, p=0.01 (notes: matches x/(1+x)^2 to 3 decimals)")
xs = [0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 8]
out['M2'] = {}
for name, G, wv in [("torus 16^2", torus2d(16), (8, 8)), ("hypercube 10", hypercube(10), tuple([0] * 10))]:
    d = G.degree(wv); N = G.number_of_nodes(); row = []
    for x in xs:
        A = ArcGraph(G, wv, x * d / N)
        m, se, pk = plateau(A, 0.01, 6000, 4)
        row.append(m)
        print(f"{name} x={x}: plateau={m:.4f} ± {se:.4f}  x/(1+x)^2={x/(1+x)**2:.4f}", flush=True)
    out['M2'][name] = row

hdr("M3 coin-stage loop breaking: torus 16^2, ell=4/N, p=0.01, T=6000, 6 shots (notes: plateau .251->.0044, peak .659->.635)")
A = ArcGraph(torus2d(16), (8, 8), 4 / 256)
out['M3'] = {}
for pl in [0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]:
    m, se, pk = plateau(A, 0.01, 6000, 6, p_loop=pl)
    print(f"p_loop={pl}: peak={pk:.3f} plateau={m:.4f} ± {se:.4f}", flush=True)
    out['M3'][str(pl)] = dict(peak=pk, plateau=m, se=se)

hdr("M4 finite-N: closed form on cycles N=16..256 and torus 4x4 (notes: limit from above; 0.2842 at N=16, x*<1)")
out['M4'] = {}
for n in [16, 64, 256]:
    A = ArcGraph(cycle(n), 0, 2 / n); cf = A.closed_form()
    # scan x near 1
    best = max(((x, ArcGraph(cycle(n), 0, x * 2 / n).closed_form()['P']) for x in np.linspace(0.9, 1.1, 81)), key=lambda t: t[1])
    print(f"cycle N={n}: P_inf(x=1)={cf['P']:.5f}  argmax x*≈{best[0]:.4f}  P(x*)={best[1]:.5f}   c=N(1-x*)≈{n*(1-best[0]):.2f}", flush=True)
    out['M4'][n] = dict(P1=cf['P'], xstar=best[0])
json.dump(out, open('check2_out.json', 'w'), indent=1)
print("done", time.time() - t0)
