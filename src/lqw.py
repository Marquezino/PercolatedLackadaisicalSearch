"""Lackadaisical quantum-walk search under dynamic broken-link noise: the model
and both engines (state-vector Monte Carlo; exact percolation-averaged channel).

Adapted from verification-code/lqw.py, which was matched to the published code of
Vieira, Maculan and Marquezino, Quantum Inf. Process. 25:183 (2026) to 2e-16 on
identical broken-link masks.  Every convention below is fixed by Section 3 of
agent-spec.md:

  - one real amplitude per arc u->v and one per vertex loop; arc 2e = u->v and
    arc 2e+1 = v->u for edge e = (u, v) in the order of G.edges(); the loop of
    vertex v is index 2|E| + v;
  - one step is oracle, then coin, then shift;
  - the oracle flips the sign of every local component of w, the loop included;
  - a broken edge leaves both its arcs alone; the loop never moves;
  - the coin vector at v is (1, ..., 1, sqrt(ell_v)), the loop last.

No plotting here.
"""
import numpy as np
import networkx as nx


class ArcGraph:
    """The arc/loop state space of one graph with one marked vertex.

    oracle_on = False is the Section 3 oracle switch, used by check C6 only.
    """

    def __init__(self, G, marked, ell, oracle_on=True):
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
        # the partner of arc 2e is 2e+1 and vice versa; a loop is its own partner,
        # which np.arange already gives for the indices from 2E on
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
        self.w = w                            # unnormalised local |s_v> components
        self.norm2 = self.deg + self.ell_v    # ||w_local||^2 per vertex
        self.marked = idx[marked]
        self.marked_mask = av == self.marked
        self.is_loop = np.zeros(D, dtype=bool)
        self.is_loop[2 * E:] = True
        self.oracle_on = oracle_on

    # --- operators on state vectors ---
    def psi0(self):
        return self.w / np.sqrt(self.norm2[self.arc_vertex]) / np.sqrt(self.N)

    def oracle(self, psi):
        if not self.oracle_on:
            return psi.copy()
        out = psi.copy()
        out[self.marked_mask] *= -1
        return out

    def coin(self, psi, w=None, norm2=None):
        """C_v = 2|s_v><s_v| - I in every local space at once: bincount gives the
        per-vertex projection <s_v|psi_v>, which is then broadcast back onto that
        vertex's local components through proj[arc_vertex]."""
        if w is None:
            w, norm2 = self.w, self.norm2
        proj = np.bincount(self.arc_vertex, weights=w * psi, minlength=self.N) / norm2
        return 2 * w * proj[self.arc_vertex] - psi

    def loop_coin_weights(self, loop_present):
        """The coin weight vector and per-vertex norms when the loops of the
        vertices with loop_present = False are absent for this step."""
        w = self.w.copy()
        w[2 * self.E:][~loop_present] = 0.0
        norm2 = self.norm2 - np.where(loop_present, 0.0, self.ell_v)
        return w, norm2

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
            psi = self.coin(psi, *self.loop_coin_weights(loop_present))
        return self.shift(psi, intact)

    def success(self, psi):
        return float(np.sum(psi[self.marked_mask] ** 2))

    def unitary(self, intact, loop_present=None):
        """Dense matrix of U_K = S_K C R."""
        I = np.eye(self.D)
        return np.column_stack([self.step(I[:, j], intact, loop_present)
                                for j in range(self.D)])

    def coin_matrix(self, loop_present=None):
        """Dense matrix of the coin, optionally with some loops absent."""
        I = np.eye(self.D)
        args = () if loop_present is None else self.loop_coin_weights(loop_present)
        return np.column_stack([self.coin(I[:, j], *args) for j in range(self.D)])

    def oracle_matrix(self):
        if not self.oracle_on:
            return np.eye(self.D)
        return np.diag(np.where(self.marked_mask, -1.0, 1.0))

    # --- engine 1: state-vector Monte Carlo ---
    def run_mc(self, p, T, rng, p_loop=0.0, norm_every=1000, norm_tol=1e-9):
        """One run of T steps; returns P_t after every step."""
        psi = self.psi0()
        P = np.empty(T)
        for t in range(T):
            intact = rng.random(self.E) >= p
            lp = None if p_loop == 0.0 else (rng.random(self.N) >= p_loop)
            psi = self.step(psi, intact, lp)
            P[t] = self.success(psi)
            if norm_every and (t + 1) % norm_every == 0:
                dev = abs(np.linalg.norm(psi) - 1.0)
                if dev > norm_tol:
                    raise RuntimeError(
                        f'norm deviates from 1 by {dev:.2e} at step {t + 1}')
        return P

    # --- engine 2: exact percolation-averaged channel (small graphs only) ---
    def _apply_edge_factors(self, M, p):
        """M <- (1 - p) M[perm_e, :] + p M for every edge; the factors commute."""
        D = self.D
        for e in range(self.E):
            perm = np.arange(D)
            perm[2 * e], perm[2 * e + 1] = 2 * e + 1, 2 * e      # the arc swap P_e
            # vec is row-major, so row D*i + j of M carries the pair (i, j).  Sending
            # that row to the one for (P_e i, P_e j) applies P_e (x) P_e on the left,
            # i.e. M <- (P_e (x) P_e) M as a row permutation rather than a product.
            big = (perm[:, None] * D + perm[None, :]).ravel()
            M = (1 - p) * M[big, :] + p * M
        return M

    def channel_superop(self, p):
        """Phi = E_K[U_K (x) U_K] on row-major vec(rho), dense D^2 x D^2, real."""
        CR = self.unitary(np.zeros(self.E, dtype=bool))   # S = I, so this is C R
        return self._apply_edge_factors(np.kron(CR, CR), p)

    def loop_channel_superop(self, p, p_loop):
        """Phi with independent edge failure p and loop failure p_loop per vertex.

        E[C (x) C] has blocks E[C_v] (x) E[C_u] for u != v and
        (1 - p_loop) C_v (x) C_v + p_loop C_v' (x) C_v' for u = v, where C_v' is
        the coin with the loop of v absent; then Phi = E[S (x) S] E[C (x) C] (R (x) R).
        """
        D = self.D
        C0 = self.coin_matrix()
        present = np.ones(self.N, dtype=bool)
        Cabs = {}
        for v in range(self.N):
            lp = present.copy()
            lp[v] = False
            Cabs[v] = self.coin_matrix(lp)

        # C is block diagonal by vertex and the loops fail independently, so
        # E[C] = C0 + p_loop * sum_v (Cabs_v - C0): each term touches only block v.
        EC = C0 + p_loop * sum(Cabs[v] - C0 for v in range(self.N))
        # kron(E[C], E[C]) is E[C (x) C] only OFF the diagonal, where the two slots
        # sit at different vertices and are independent.  The same-vertex blocks are
        # correlated -- one draw decides both -- so each is overwritten below with
        # its true mixture (1 - p_loop) C_v (x) C_v + p_loop C_v' (x) C_v'.
        M = np.kron(EC, EC)
        for v in range(self.N):
            loc = np.nonzero(self.arc_vertex == v)[0]
            rows = (loc[:, None] * D + loc[None, :]).ravel()
            B0 = np.kron(C0[np.ix_(loc, loc)], C0[np.ix_(loc, loc)])
            B1 = np.kron(Cabs[v][np.ix_(loc, loc)], Cabs[v][np.ix_(loc, loc)])
            M[np.ix_(rows, rows)] = (1 - p_loop) * B0 + p_loop * B1
        R = self.oracle_matrix()
        M = M @ np.kron(R, R)
        return self._apply_edge_factors(M, p)

    def _diag_index(self):
        return np.arange(self.D) * self.D + np.arange(self.D)

    def success_from_vec(self, r):
        return float(np.sum(r[self._diag_index()][self.marked_mask]))

    def exact_dynamics(self, p, T, Phi=None):
        """Iterate the exact averaged channel; returns P_t per step."""
        if Phi is None:
            Phi = self.channel_superop(p)
        psi0 = self.psi0()
        r = np.outer(psi0, psi0).ravel()
        out = np.empty(T)
        for t in range(T):
            r = Phi @ r
            out[t] = self.success_from_vec(r)
        return out

    def exact_limit(self, Phi, nsq=16):
        """P at even and at odd steps after applying Phi^(2^nsq) to vec(rho0)."""
        M = Phi.copy()
        for _ in range(nsq):
            M = M @ M
        psi0 = self.psi0()
        r = M @ np.outer(psi0, psi0).ravel()
        even = self.success_from_vec(r)
        odd = self.success_from_vec(Phi @ r)
        return even, odd


# ---------- graph builders ----------
def cycle(n):
    return nx.cycle_graph(n)


def torus2d(L):
    return nx.grid_2d_graph(L, L, periodic=True)


def hypercube(n):
    return nx.hypercube_graph(n)


def path4():
    return nx.path_graph(4)


def two_triangles():
    """Two triangles joined through vertex 6, which is the marked vertex."""
    return nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (6, 0), (6, 3)])


#: the edge list Section 4 pins for random_regular(3, 6, seed=0)
RANDOM_REGULAR_6_EDGES = [(0, 1), (0, 4), (0, 5), (1, 2), (1, 4),
                          (2, 3), (2, 5), (3, 4), (3, 5)]


def random_regular6():
    """random_regular(3, 6, seed=0), with the edge list of Section 4 asserted:
    arc indexing follows the order of G.edges(), so the order matters."""
    G = nx.random_regular_graph(3, 6, seed=0)
    edges = [tuple(sorted(e)) for e in G.edges()]
    if edges != RANDOM_REGULAR_6_EDGES:
        raise RuntimeError(
            f'networkx gives {edges} for random_regular(3, 6, seed=0); '
            f'Section 4 pins {RANDOM_REGULAR_6_EDGES}')
    return G


def tail_mean(P, frac=0.1):
    """The plateau: the mean of P_t over the last 10% of a run."""
    k = max(1, int(len(P) * frac))
    return float(np.mean(P[-k:]))
