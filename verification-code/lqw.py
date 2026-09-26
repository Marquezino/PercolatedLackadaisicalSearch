"""Independent re-implementation of lackadaisical QW search under dynamic
broken-link percolation, on an arbitrary connected graph.

Conventions (chosen to match the published description, not the published code):
  - State: one real amplitude per arc (u->v) for every edge {u,v}, plus one
    "stay" amplitude per vertex.  Arc 2e = u->v, arc 2e+1 = v->u for edge e=(u,v);
    stay arc of vertex v is 2|E| + v.
  - Step: oracle (sign flip of all amplitudes at the marked vertex), then Grover
    coin at each vertex with |s_c> ∝ (1,...,1, sqrt(ell_v)), then flip-flop shift.
  - Broken edge: the shift acts as identity on its two arcs.  Self-loop: identity always.
  - Initial state: uniform over vertices, |s_c> at every vertex.
"""
import numpy as np
import networkx as nx


class ArcGraph:
    def __init__(self, G, marked, ell):
        self.nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(self.nodes)}
        self.N = N = len(self.nodes)
        self.edges = [(idx[u], idx[v]) for u, v in G.edges()]
        self.E = E = len(self.edges)
        self.D = D = 2 * E + N
        av = np.empty(D, dtype=int)
        for e, (u, v) in enumerate(self.edges):
            av[2 * e] = u
            av[2 * e + 1] = v
        av[2 * E:] = np.arange(N)
        self.arc_vertex = av
        partner = np.arange(D)
        partner[0:2 * E:2] = np.arange(1, 2 * E, 2)
        partner[1:2 * E:2] = np.arange(0, 2 * E, 2)
        self.partner = partner
        self.deg = np.bincount(av[:2 * E], minlength=N).astype(float)
        if np.isscalar(ell):
            self.ell_v = np.full(N, float(ell))
        else:
            self.ell_v = np.array([ell[v] for v in self.nodes], dtype=float)
        w = np.ones(D)
        w[2 * E:] = np.sqrt(self.ell_v)
        self.w = w                      # unnormalised local |s_c> components
        self.norm2 = self.deg + self.ell_v   # ||w_local||^2 per vertex
        self.marked = idx[marked]
        self.marked_mask = av == self.marked
        self.is_loop = np.zeros(D, dtype=bool)
        self.is_loop[2 * E:] = True

    # --- operators on state vectors ---
    def psi0(self):
        return self.w / np.sqrt(self.norm2[self.arc_vertex]) / np.sqrt(self.N)

    def oracle(self, psi):
        out = psi.copy()
        out[self.marked_mask] *= -1
        return out

    def coin(self, psi, w=None, norm2=None):
        if w is None:
            w, norm2 = self.w, self.norm2
        proj = np.bincount(self.arc_vertex, weights=w * psi, minlength=self.N) / norm2
        return 2 * w * proj[self.arc_vertex] - psi

    def shift(self, psi, intact):
        """intact: bool array over edges."""
        out = psi.copy()
        m = np.repeat(intact, 2)
        idx = np.nonzero(m)[0]
        out[idx] = psi[self.partner[idx]]
        return out

    def step(self, psi, intact, loop_present=None):
        psi = self.oracle(psi)
        if loop_present is None:
            psi = self.coin(psi)
        else:
            # coin-stage loop breaking: vertices with loop_present=False use Grover-d coin
            w = self.w.copy()
            w[2 * self.E:][~loop_present] = 0.0
            norm2 = self.norm2 - np.where(loop_present, 0.0, self.ell_v)
            psi = self.coin(psi, w, norm2)
        return self.shift(psi, intact)

    def success(self, psi):
        return float(np.sum(psi[self.marked_mask] ** 2))

    def unitary(self, intact):
        """Dense matrix of U'_K = S_K C R."""
        I = np.eye(self.D)
        return np.column_stack([self.step(I[:, j], intact) for j in range(self.D)])

    # --- Monte Carlo ---
    def run_mc(self, p, T, rng, p_loop=0.0, record=True):
        psi = self.psi0()
        P = np.empty(T)
        for t in range(T):
            intact = rng.random(self.E) >= p
            lp = None if p_loop == 0.0 else (rng.random(self.N) >= p_loop)
            psi = self.step(psi, intact, lp)
            P[t] = self.success(psi)
        return P

    # --- attractor subspaces from the explicit construction in the notes ---
    def sym_basis(self):
        """Basis of edge-symmetric states (alpha=beta on every edge), D x (E+N)."""
        B = np.zeros((self.D, self.E + self.N))
        for e in range(self.E):
            B[2 * e, e] = 1.0
            B[2 * e + 1, e] = 1.0
        for v in range(self.N):
            B[2 * self.E + v, self.E + v] = 1.0
        return B

    def _local_constraints(self, v, kind):
        """Rows (as D-vectors) of linear constraints at vertex v.
        kind='perp': psi_v ⟂ s_c  (1 row).  kind='par': psi_v ∝ s_c (d_v rows)."""
        arcs = np.nonzero(self.arc_vertex == v)[0]
        rows = []
        if kind == 'perp':
            r = np.zeros(self.D)
            r[arcs] = self.w[arcs]
            rows.append(r)
        else:
            a0 = arcs[0]
            for a in arcs[1:]:
                r = np.zeros(self.D)
                r[a] = self.w[a0]
                r[a0] = -self.w[a]
                rows.append(r)
        return rows

    def trapped(self, sign):
        """Orthonormal basis (D x m) of T_+ (sign=+1) or T_- (sign=-1)."""
        B = self.sym_basis()
        rows = []
        for v in range(self.N):
            if v == self.marked:
                rows += self._local_constraints(v, 'perp' if sign > 0 else 'par')
            else:
                rows += self._local_constraints(v, 'par' if sign > 0 else 'perp')
        A = np.array(rows) @ B
        # null space of A within sym coordinates
        u, s, vt = np.linalg.svd(A)
        tol = 1e-10 * max(1.0, s.max() if s.size else 1.0)
        rank = int(np.sum(s > tol))
        ns = vt[rank:].T          # (E+N) x m
        V = B @ ns
        q, _ = np.linalg.qr(V) if V.shape[1] > 0 else (V, None)
        return q

    def closed_form(self):
        """P_inf from  rho_inf = |<T|psi0>|^2 |T><T| + Pi_- rho0 Pi_- + Tr(Pi_rest rho0) Pi_rest/dim."""
        Tp = self.trapped(+1)
        Tm = self.trapped(-1)
        psi0 = self.psi0()
        Pw = self.marked_mask.astype(float)
        Pp = Tp @ Tp.T
        Pm = Tm @ Tm.T
        Prest = np.eye(self.D) - Pp - Pm
        drest = self.D - Tp.shape[1] - Tm.shape[1]
        # term 1
        c = Tp.T @ psi0                    # coefficients
        t1 = float(np.sum(((Tp @ c) ** 2) * Pw)) if Tp.shape[1] else 0.0
        # term 2
        v = Pm @ psi0
        t2 = float(np.sum(v ** 2 * Pw))
        # term 3
        wrest = float(psi0 @ Prest @ psi0)
        t3 = wrest * float(np.trace(Prest * Pw[:, None])) / drest if drest > 0 else 0.0
        return dict(P=t1 + t2 + t3, t1=t1, t2=t2, t3=t3,
                    dimTp=Tp.shape[1], dimTm=Tm.shape[1], dimrest=drest)

    # --- exact percolation-averaged channel (small graphs only) ---
    def channel_superop(self, p):
        """Superoperator Phi = E_K[U_K ⊗ U_K] on row-major vec(rho), dense D^2 x D^2 (real)."""
        D = self.D
        CR = self.unitary(np.zeros(self.E, dtype=bool))   # all edges broken -> S = I, so this is C R
        M = np.kron(CR, CR)
        # apply edge factors: M <- (1-p) Pi_e M + p M, where Pi_e permutes (i,j)->(P_e i, P_e j)
        for e in range(self.E):
            perm = np.arange(D)
            perm[2 * e], perm[2 * e + 1] = 2 * e + 1, 2 * e
            big = (perm[:, None] * D + perm[None, :]).ravel()
            M = (1 - p) * M[big, :] + p * M
        return M

    def generators(self):
        """U_full and U_{full - e} for each e: their algebra contains every U_K."""
        full = np.ones(self.E, dtype=bool)
        gens = [self.unitary(full)]
        for e in range(self.E):
            k = full.copy()
            k[e] = False
            gens.append(self.unitary(k))
        return gens

    def attractor_dims(self, tol=1e-8):
        """dim of {X : U_K X U_K^T = lambda X for all K} for lambda = +1, -1, via
        the PSD matrix sum_i (2I -/+ G_i -/+ G_i^T), G_i = U_i ⊗ U_i."""
        D2 = self.D ** 2
        Mp = np.zeros((D2, D2))
        Mm = np.zeros((D2, D2))
        for U in self.generators():
            G = np.kron(U, U)
            Mp += 2 * np.eye(D2) - G - G.T
            Mm += 2 * np.eye(D2) + G + G.T
        ep = np.linalg.eigvalsh(Mp)
        em = np.linalg.eigvalsh(Mm)
        return int(np.sum(np.abs(ep) < tol)), int(np.sum(np.abs(em) < tol))

    def exact_dynamics(self, p, T, every=1):
        """Iterate the exact averaged channel; return success probability per step."""
        Phi = self.channel_superop(p)
        psi0 = self.psi0()
        r = np.outer(psi0, psi0).ravel()
        Pw = self.marked_mask
        diag_idx = np.arange(self.D) * self.D + np.arange(self.D)
        out = np.empty(T)
        for t in range(T):
            r = Phi @ r
            out[t] = float(np.sum(r[diag_idx][Pw]))
        return out


# ---------- graph builders ----------
def cycle(n):
    return nx.cycle_graph(n)

def torus2d(L):
    return nx.grid_2d_graph(L, L, periodic=True)

def torus3d(L):
    return nx.grid_graph(dim=[L, L, L], periodic=True)

def triangular_torus(L):
    G = nx.Graph()
    for x in range(L):
        for y in range(L):
            for dx, dy in [(1, 0), (0, 1), (1, 1)]:
                G.add_edge((x, y), ((x + dx) % L, (y + dy) % L))
    return G

def king_torus(L):
    G = nx.Graph()
    for x in range(L):
        for y in range(L):
            for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
                G.add_edge((x, y), ((x + dx) % L, (y + dy) % L))
    return G

def hypercube(n):
    return nx.hypercube_graph(n)

def tail_mean(P, frac=0.1):
    k = max(1, int(len(P) * frac))
    return float(np.mean(P[-k:]))
