import sys; sys.path.insert(0,'.')
import numpy as np, networkx as nx
from lqw import *
def limit_P(A, p=0.3, nsq=14):
    Phi = A.channel_superop(p); M = Phi.copy()
    for _ in range(nsq): M = M @ M
    psi0 = A.psi0(); r = M @ np.outer(psi0, psi0).ravel()
    diag = np.arange(A.D)*A.D + np.arange(A.D)
    return float(np.sum(r[diag][A.marked_mask]))
print("H1: dim T+ = #components of G-w ; H2: fixed points = dimT+^2 + dimT-^2 + 1 ; H3: corrected closed form exact.  All connected graphs N=4..6, all markings, ell_v=d_v/N")
tot=h1=h2=h3=0; cut_min=0; worst=0; maxD=0
for g in [x for x in nx.graph_atlas_g() if 4 <= x.number_of_nodes() <= 6 and nx.is_connected(x)]:
    n=g.number_of_nodes(); dmin=min(d for _,d in g.degree())
    for wv in g.nodes():
        A = ArcGraph(g, wv, {v: g.degree(v)/n for v in g.nodes()}); maxD=max(maxD,A.D)
        cf = A.closed_form(); Pe = limit_P(A)
        h = g.copy(); h.remove_node(wv); ncomp = nx.number_connected_components(h)
        dp, dm = A.attractor_dims(tol=1e-7)
        tot+=1; h1 += cf['dimTp']==ncomp; h2 += dp == cf['dimTp']**2 + cf['dimTm']**2 + 1; h3 += abs(cf['P']-Pe)<1e-8; worst=max(worst,abs(cf['P']-Pe))
        if g.degree(wv)==dmin and ncomp>1: cut_min+=1
        if dp != cf['dimTp']**2 + cf['dimTm']**2 + 1: print("  H2 fails:", n, list(g.edges()), wv, dp, cf)
print(f"cases {tot}: H1 ok {h1}, H2 ok {h2}, H3 ok {h3} (worst err {worst:.1e}); min-degree cut vertices {cut_min}; max D {maxD}")
print("\nN=7 counterexample to 'min degree suffices': two triangles {a,b,c},{d,e,f} plus w~a, w~d (w has min degree 2 and is a cut vertex)")
g = nx.Graph([(0,1),(1,2),(0,2),(3,4),(4,5),(3,5),(6,0),(6,3)])
A = ArcGraph(g, 6, {v: g.degree(v)/7 for v in g.nodes()}); cf = A.closed_form(); Pe = limit_P(A); dp, dm = A.attractor_dims(tol=1e-7)
Tp = A.trapped(+1); c = Tp.T @ A.psi0(); v1 = Tp @ c   # projection of psi0 on T+
# 'naive' one-dimensional closed form using the explicit vector (all moving arcs 1, loops sqrt(ell_v), marked loop -d_w/sqrt(ell_w))
T1 = np.ones(A.D); T1[2*A.E:] = np.sqrt(A.ell_v); T1[2*A.E + A.marked] = -A.deg[A.marked]/np.sqrt(A.ell_v[A.marked]); T1 /= np.linalg.norm(T1)
psi0 = A.psi0(); Pw = A.marked_mask.astype(float)
Tm = A.trapped(-1); Pm = Tm @ Tm.T; Prest1 = np.eye(A.D) - np.outer(T1,T1) - Pm; drest1 = A.D - 1 - Tm.shape[1]
naive = (psi0@T1)**2 * float(np.sum(T1**2*Pw)) + float(np.sum((Pm@psi0)**2*Pw)) + float(psi0@Prest1@psi0)*float(np.trace(Prest1*Pw[:,None]))/drest1
print(f"deg w = {g.degree(6)}, min deg = {min(d for _,d in g.degree())}, dimT+={cf['dimTp']}, dimT-={cf['dimTm']}, fixed points={dp} = {cf['dimTp']**2}+{cf['dimTm']**2}+1 ?  ; corrected closed={cf['P']:.6f} exact={Pe:.6f} diff={abs(cf['P']-Pe):.1e} ; naive 1-dim closed form={naive:.6f} diff={abs(naive-Pe):.2e}")
