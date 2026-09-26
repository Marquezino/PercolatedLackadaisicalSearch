# Independent verification code (session of 2026-09-17/18)

`lqw.py` is a from-scratch implementation of the lackadaisical flip-flop Grover search walk under dynamic
broken-link noise on an arbitrary connected graph, with two engines (state-vector Monte Carlo; exact
percolation-averaged channel) and the attractor machinery (T+, T- bases, closed form, fixed-point counts,
complement irreducibility test). It was matched to the published repository
(github.com/Marquezino/NoiseLackadaisicalQW) to 2e-16 on identical broken-link masks (check1, control C4).

| Script | What it checks | Log |
|---|---|---|
| check1_exact.py | Controls C1-C5; 4-cycle T+ and 9/49; counts 11/227/843; closed form vs exact channel; regular graphs N<=6; P4 and all graphs N=4,5 | check1_exact.log |
| check2_mc.py | MC vs exact on 4x4; 1/d table; x-collapse on torus 16^2 and hypercube 10; loop breaking (per-run-max peak, superseded by check9); finite-N optimum | check2_mc.log, check2_out.json |
| check3_irregular.py | P4 and all graphs N=4,5 under four loop-weight regimes | (printed) |
| check4_cut.py | dim T+ = components of G-w; count = dimT+^2 + dimT-^2 + 1; corrected closed form on all 801 pairs N=4..6; N=7 counterexample to min-degree | (printed) |
| check5_stationary.py | Vertex marginal stationary for non-uniform initial states (period-2 in the full state) | (printed) |
| check6_irreducible.py | Literature control (Mares 2022: 326/36, 18/8); complement irreducibility on 4x4, 6x6, 8x8 tori, hypercubes 5, 6, triangular 6x6, cycle 30 | check6_irreducible.log |
| check7_local.py | Local implications of Mares App. A (Test A: -1 sector; Test B: +1 propagation) with weighted loops and oracle | (printed) |
| check8_peak.py, check9_peak32.py | Loop-failure sweep with the coherent-peak estimator = max over the first 2L log2 N steps of the run-averaged P_t; 8 and 32 runs | (printed) |
| check10_loopchannel.py | Exact channel with edge failure p and loop failure q: attractor dims and exact limit (d_w+1)/(D-m) on 4-cycle, 3x3, 4x4 | (printed) |
| check11_cesaro.py | Noiseless (p=0) time average of P_t on tori, cycle, hypercube | (printed) |
| check12_loop16.py | 16x16 torus: m = 254 loop-free trapped states avoiding w; exact loop-failure limit 0.004873; MC at T=30000 agrees | (printed) |
| symbolic_checks.wl | Mathematica: exact +1 term and its limit; Test A symbolic at degree 2 | — |

Key numbers: see roadmap.md Section 11.
