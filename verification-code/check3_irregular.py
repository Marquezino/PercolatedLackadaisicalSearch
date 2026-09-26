import sys; sys.path.insert(0,'.')
import numpy as np, networkx as nx
from lqw import *
def limit_P(A, p=0.3, nsq=14):
    Phi = A.channel_superop(p); M = Phi.copy()
    for _ in range(nsq): M = M @ M
    psi0 = A.psi0(); r = M @ np.outer(psi0, psi0).ravel()
    diag = np.arange(A.D)*A.D + np.arange(A.D)
    return float(np.sum(r[diag][A.marked_mask]))
g = nx.path_graph(4)
print("P4 marked at interior vertex 1, several loop-weight regimes:")
regimes = {"ell_v=d_v/N": lambda v: g.degree(v)/4, "ell_v=2d_v/N": lambda v: 2*g.degree(v)/4, "ell_v=0.5 d_v/N": lambda v: 0.5*g.degree(v)/4,
           "uniform ell=0.5": lambda v: 0.5, "uniform ell=0.1": lambda v: 0.1, "uniform ell=1": lambda v: 1.0, "uniform ell=2": lambda v: 2.0}
for name, f in regimes.items():
    A = ArcGraph(g, 1, {v: f(v) for v in g.nodes()})
    cf = A.closed_form(); Pe = limit_P(A); dp, dm = A.attractor_dims()
    print(f"  {name:16s} closed={cf['P']:.6f} exact={Pe:.6f} diff={abs(cf['P']-Pe):.2e}  dimT+={cf['dimTp']} dimT-={cf['dimTm']} fp={dp} pred={1+cf['dimTm']**2+1} (-1)={dm}")
print("\nAll connected graphs N=4,5, all markings, uniform ell in {0.1, 0.5, 2}: failures of closed form (err>1e-8)")
for ell in [0.1, 0.5, 2.0]:
    minfail=mintot=abovefail=abovetot=0; worst=0; extra_min=0; extra_above=0
    for gg in [x for x in nx.graph_atlas_g() if 4 <= x.number_of_nodes() <= 5 and nx.is_connected(x)]:
        dmin = min(d for _, d in gg.degree())
        for wv in gg.nodes():
            A = ArcGraph(gg, wv, ell); cf = A.closed_form(); err = abs(cf['P'] - limit_P(A)); worst=max(worst,err)
            dp, dm = A.attractor_dims(); extra = dp != 1 + cf['dimTm']**2 + 1
            if gg.degree(wv) == dmin:
                mintot += 1; minfail += err > 1e-8; extra_min += extra
            else:
                abovetot += 1; abovefail += err > 1e-8; extra_above += extra
    print(f"  ell={ell}: min-deg markings {mintot}: closed-form failures {minfail}, extra attractors {extra_min};  above-min {abovetot}: failures {abovefail}, extra attractors {extra_above}; worst err {worst:.1e}")
