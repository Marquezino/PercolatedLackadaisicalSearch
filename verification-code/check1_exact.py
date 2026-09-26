import sys, time
import numpy as np, networkx as nx
sys.path.insert(0, '.')
sys.path.insert(0, 'pubrepo/src')
from lqw import *

rng = np.random.default_rng(1)
t0 = time.time()

def hdr(s): print(f"\n=== {s} ===", flush=True)

# ---------------- CONTROLS (expected values stated before running) ----------------
hdr("C1 unitarity of U_K for random K on 3x3 torus (expect < 1e-12)")
A = ArcGraph(torus2d(3), (1, 1), 4 / 9)
worst = 0
for _ in range(5):
    K = rng.random(A.E) >= 0.5
    U = A.unitary(K)
    worst = max(worst, np.abs(U.T @ U - np.eye(A.D)).max())
print("max |U^T U - I| =", worst)

hdr("C2 channel is unital: Phi(vec I) = vec I on 4-cycle (expect < 1e-12)")
A4 = ArcGraph(cycle(4), 0, 0.5)
Phi = A4.channel_superop(0.3)
vI = np.eye(A4.D).ravel()
print("max |Phi vecI - vecI| =", np.abs(Phi @ vI - vI).max())
print("trace preservation: max |vecI^T Phi - vecI^T| =", np.abs(vI @ Phi - vI).max())

hdr("C3 p=1 control: S=I, CR psi0 = psi0 with sign flip at w, so P_t = 1/N exactly (expect 0.25 on 4-cycle)")
P = A4.run_mc(1.0, 10, rng)
print("MC P_t:", np.round(P, 12))
P = A4.exact_dynamics(1.0, 6)
print("exact-channel P_t:", np.round(P, 12))

hdr("C4 match published code on 16x16 torus, ell=4/N, identical broken-link masks, 300 steps (expect max|dP| < 1e-12)")
import noisylack as nl
L = 16; N = L * L; ell = 4 / N
G = torus2d(L); wv = (L // 2, L // 2)
A16 = ArcGraph(G, wv, ell)
node_idx = {v: i for i, v in enumerate(A16.nodes)}
# per-step masks: draw an adjacency in the published format, translate to my edge mask
mask_rng = np.random.default_rng(7)
def draw_adj(p):
    adj = mask_rng.random((N, N))
    adj = (adj >= p).astype(float)
    adj = np.tril(adj) + np.triu(adj.T, 1)
    return np.reshape(adj, (L, L, L, L)).astype(bool)
masks = [draw_adj(0.05) for _ in range(300)]
it = iter(masks)
nl.generate_adjacency = lambda L_, p_: next(it)
wp, _, _ = nl.experiment(L=L, num_steps=300, ell=ell, bl_prob=0.05, shots=1)
# mine, with the same masks
psi = A16.psi0(); mine = []
for t in range(300):
    adj = masks[t]
    intact = np.array([adj[u[0], u[1], v[0], v[1]] for (u, v) in [(A16.nodes[a], A16.nodes[b]) for a, b in A16.edges]])
    psi = A16.step(psi, intact)
    mine.append(A16.success(psi))
print("max |P_mine - P_published| =", np.abs(np.array(mine) - wp).max())
print("P at t=299:", mine[-1], wp[-1])

hdr("C5 vertex-transitivity: 3x3 torus closed form and exact dynamics identical for two marked vertices (expect equal to 1e-12)")
for wv in [(0, 0), (1, 2)]:
    A = ArcGraph(torus2d(3), wv, 4 / 9)
    cf = A.closed_form()
    print(wv, "closed form P =", cf['P'])

# ---------------- CLAIMS ----------------
hdr("K1 4-cycle, ell=0.5: T+ vector and the +1 term (notes: moving 1, loops .707, marked loop -2.828, term1 = 9/49 = 0.183673)")
Tp = A4.trapped(+1)
v = Tp[:, 0] / Tp[0, 0]
print("dim T+ =", Tp.shape[1], " T+ (normalised to moving arc = 1):", np.round(v, 4))
cf = A4.closed_form()
print("terms:", {k: round(x, 6) if isinstance(x, float) else x for k, x in cf.items()}, " 9/49 =", 9 / 49)

hdr("K2/K3 fixed-point counts and closed form vs exact dynamics (notes: counts 11, 227, 843; agreement 1e-12)")
def limit_P(A, p, nsq=16):
    Phi = A.channel_superop(p)
    M = Phi.copy()
    for _ in range(nsq):
        M = M @ M
    psi0 = A.psi0(); r0 = np.outer(psi0, psi0).ravel()
    diag = np.arange(A.D) * A.D + np.arange(A.D)
    r = M @ r0
    Pe = float(np.sum(r[diag][A.marked_mask]))
    r2 = Phi @ r
    Po = float(np.sum(r2[diag][A.marked_mask]))
    return Pe, Po
cases = [("4-cycle", cycle(4), 0, 2 / 4), ("3x3 torus", torus2d(3), (1, 1), 4 / 9), ("4x4 torus", torus2d(4), (2, 2), 4 / 16)]
for name, G, wv, ells in cases:
    A = ArcGraph(G, wv, ells)
    dp, dm = A.attractor_dims()
    cf = A.closed_form()
    pred = 1 + cf['dimTm'] ** 2 + 1
    print(f"{name}: D={A.D} |E|={A.E}  dimT+={cf['dimTp']} dimT-={cf['dimTm']} (formula |E|-d_w+1={A.E - int(A.deg[A.marked]) + 1})"
          f"  fixed points={dp} (pred {pred})  (-1)-attractors={dm} (2*dimT- = {2 * cf['dimTm']})", flush=True)
    for xfac in [0.5, 1.0, 2.0]:
        B = ArcGraph(G, wv, ells * xfac)
        cfb = B.closed_form()
        for p in [0.1, 0.3]:
            Pe, Po = limit_P(B, p)
            print(f"   x={xfac} p={p}: closed={cfb['P']:.12f} exact even={Pe:.12f} odd={Po:.12f} diff={abs(cfb['P'] - Pe):.2e} even-odd={abs(Pe - Po):.1e}  [t1={cfb['t1']:.4f} t2={cfb['t2']:.4f} t3={cfb['t3']:.4f}]", flush=True)
print("elapsed", time.time() - t0)

hdr("K4 |T+> is a common eigenvector of U_K (notes: <= 3e-16)")
for name, G, wv, ells in cases:
    A = ArcGraph(G, wv, ells); Tp = A.trapped(+1)[:, 0]; Tm = A.trapped(-1)
    worst = 0; worstm = 0
    for _ in range(20):
        K = rng.random(A.E) >= 0.35
        worst = max(worst, np.linalg.norm(A.step(Tp, K) - Tp))
        worstm = max(worstm, np.abs(np.column_stack([A.step(Tm[:, j], K) for j in range(Tm.shape[1])]) + Tm).max())
    print(f"{name}: max ||U_K T+ - T+|| = {worst:.1e};  max |U_K T- + T-| = {worstm:.1e}")

hdr("K6 all connected regular graphs N<=6, every marking: closed form vs exact dynamics (notes: 165 pairs, 4e-15)")
atlas = [g for g in nx.graph_atlas_g() if g.number_of_nodes() >= 3 and g.number_of_nodes() <= 6 and nx.is_connected(g)]
npairs = 0; worst = 0; count_ok = 0; count_bad = 0
for g in atlas:
    degs = set(d for _, d in g.degree())
    if len(degs) != 1:
        continue
    d = degs.pop(); n = g.number_of_nodes()
    for wv in g.nodes():
        A = ArcGraph(g, wv, d / n)
        cf = A.closed_form(); Pe, Po = limit_P(A, 0.3, nsq=14)
        err = abs(cf['P'] - Pe); worst = max(worst, err); npairs += 1
        dp, dm = A.attractor_dims()
        if dp == 1 + cf['dimTm'] ** 2 + 1: count_ok += 1
        else: count_bad += 1
print(f"pairs={npairs} worst |closed-exact|={worst:.1e}  count formula ok={count_ok} bad={count_bad}")

hdr("K7 irregular graphs: path 0-2-1-3 marked at interior (notes: count 9 vs pred 6, discrepancy 3e-2)")
g = nx.path_graph(4)  # 0-1-2-3 ; interior = 1
for wv in [1, 0]:
    A = ArcGraph(g, wv, {v: g.degree(v) / 4 for v in g.nodes()})
    cf = A.closed_form(); Pe, Po = limit_P(A, 0.3, nsq=14); dp, dm = A.attractor_dims()
    print(f"marked {wv} (deg {g.degree(wv)}): closed={cf['P']:.6f} exact={Pe:.6f} diff={abs(cf['P']-Pe):.2e} dimT-={cf['dimTm']} fixed points={dp} pred={1+cf['dimTm']**2+1}")

hdr("K7b all connected graphs N=4,5, all markings, ell_v = d_v/N: closed form holds when w has minimum degree? (notes: yes, no counterexample)")
minfail = 0; mintot = 0; abovefail = 0; abovetot = 0; worst_min = 0
for g in [g for g in nx.graph_atlas_g() if 4 <= g.number_of_nodes() <= 5 and nx.is_connected(g)]:
    n = g.number_of_nodes(); dmin = min(d for _, d in g.degree())
    for wv in g.nodes():
        A = ArcGraph(g, wv, {v: g.degree(v) / n for v in g.nodes()})
        cf = A.closed_form(); Pe, Po = limit_P(A, 0.3, nsq=14)
        err = abs(cf['P'] - Pe)
        if g.degree(wv) == dmin:
            mintot += 1; worst_min = max(worst_min, err)
            if err > 1e-8: minfail += 1
        else:
            abovetot += 1
            if err > 1e-8: abovefail += 1
print(f"min-degree markings: {mintot}, failures {minfail}, worst err {worst_min:.1e};  above-min markings: {abovetot}, failures {abovefail}")
print("total elapsed", time.time() - t0)
