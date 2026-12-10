# Spectral-Zeta Hypergraph Network (SZHN)

A zero-dependency Rust neural network built from the objects in the axioms document:
Hilbert spaces, the graph Laplacian, the Fiedler value, Cheeger inequalities,
spectral hypergraph theory, the Ihara zeta function ("Riemann graph hypothesis"),
and the Riemann zeta function.

```
cargo test --release                 # 45 tests: axiom groups, operators, exact gradient checks
cargo run --release --example demo   # axiom checks, certificates, training vs MLP/GCN baselines
# real data (Planetoid files are NOT bundled; point at a directory holding <name>_planetoid.{content,cites,train.idx,val.idx,test.idx}):
cargo run --release --example planetoid_bench -- <data_dir> cora 5 200 [main|depth|all]
SZHN_DATA_DIR=<data_dir> cargo test --release   # also runs the Cora loader statistics test
```

## How each section of the document is used

| Section | Module | What it does in the network |
|---|---|---|
| 1. Hilbert space | `hilbert.rs` | `RealHilbert` / `ComplexHilbert` with an empirical checker for vector-space, inner-product and completeness axioms (+ Cauchy-Schwarz, parallelogram law). Gram-Schmidt, orthogonal projection, Parseval. The random-walk Laplacian is verified self-adjoint in l2(V, d). |
| 2. Graph Laplacian | `graph.rs` | L = D - A, L_sym, L_rw; energy identity x^T L x = sum w (xi-xj)^2; nullity = #components. Rayleigh quotient of hidden states = over-smoothing monitor. |
| 3. Fiedler value | `spectral.rs` | lambda_2, Fiedler vector, variational lower bound. Training diagnostic: the Rayleigh quotient of any hidden state projected off the trivial eigenvector is **>= mu_2** (checked each layer). |
| 4. Cheeger | `spectral.rs` | mu_2/2 <= phi(G) <= sqrt(2 mu_2) with the constructive sweep cut; brute-force exact phi(G) for n <= 16; d-regular combinatorial form. |
| 5. Spectral hypergraphs | `hypergraph.rs` | Clique expansion (pair weight w/(k-1)) carries the signal; star expansion; Lovasz-extension energy sum w (max-min)^2 and **provable two-sided bounds** relating it to the clique energy (the "distortion" the document mentions). |
| 6. "Riemann graph hypothesis" | `ihara.rs` | Hashimoto matrix, Ihara-Bass identity verified numerically, Ramanujan / critical-circle test for regular graphs, and the **non-backtracking walk matrices** A_k used as a second propagation channel in the network. |
| 7. Riemann hypothesis | `zeta.rs` | Borwein's algorithm (verifies first zeros to ~1e-15), Euler product = Dirichlet series for Re s > 1. The **learnable filter taps** are c_k = Re(k^-s) = k^-sigma cos(t ln k). |

## Architecture (v0.3)

```
U_h = H W_h                       (project first, then propagate)
G_h = sum_{k=1..K} c_k(sigma_h, t_h) F_h[k-1] U_h
Z   = sum_h G_h [+ H W_skip] + b,   H' = act(LayerNorm(Z))     (last layer: identity, no norm)
F_h in { D^-1/2 A D^-1/2 powers (graph),  Kipf-Welling renormalised (GCN preset),
         non-backtracking A_j (Ihara channel) }
```

* Operators are **sparse and matrix-free** (CSR + three-term recurrences); no n x n dense tensors, so
  Cora/Citeseer/PubMed-sized graphs run. Dense Jacobi spectral quantities (mu_2, projection) only for n <= 700.
* **Operator-norm cap** (from the NBSC study): each non-backtracking tap is rescaled to spectral norm <= 1,
  with the norm estimated by power iteration. Without it the taps are expansive (see below).
* **LayerNorm** inside each hidden layer, optional **dropout**, weight decay on weight matrices only.
* Dirichlet taps `c_k = k^-sigma cos(t ln k)` with learnable or frozen (sigma, t); exact hand-derived gradients,
  verified by finite differences through the sparse recurrences, LayerNorm, dropout and the sparse-input path.
* Wide inputs (>= 128 features) use a row-sparse first layer (cost O(nnz)).
* Presets: `NetConfig::{mlp, gcn, szhn, szhn_graph_only}` and `.with_frozen_zeta()`. `data::load_planetoid_dir` loads the Planetoid files.
* Optional readout projection onto the smoothest Laplacian eigenvectors; optional energy-floor / zeta-anchor regularisers (default off:
  NBSC found a loss-side energy penalty mostly shrinks the signal).

## Measured results (Cora, canonical Planetoid split, hidden 16, Adam lr 0.01, wd 5e-4, dropout 0.5, 200 epochs)

2-layer, 5 seeds (mean +- std test accuracy):

| Model | Test acc |
|---|---|
| MLP | 0.573 +- 0.016 |
| **GCN** | **0.820 +- 0.006** |
| SZHN graph-only, learnable zeta taps | 0.787 +- 0.015 |
| SZHN graph-only, frozen taps | 0.767 +- 0.010 |
| SZHN full (graph + non-backtracking), learnable | 0.790 +- 0.007 |
| SZHN full, frozen taps | 0.762 +- 0.003 |
| SZHN full, no LayerNorm / no cap | 0.788 +- 0.008 |

Depth sweep, 3 seeds:

| Layers | GCN | SZHN (LayerNorm + cap) | SZHN (no LayerNorm, no cap) |
|---|---|---|---|
| 4 | 0.767 +- 0.013 | 0.792 +- 0.010 | 0.779 +- 0.006 |
| 8 | 0.744 +- 0.028 | 0.692 +- 0.048 | 0.534 +- 0.024 |

Non-backtracking tap norms on Cora before capping: 3.69 / 16.05 / 32.91 (orders 1-3), i.e. strongly expansive.

What this does and does not show:
* A plain GCN **beats every SZHN variant at 2 layers**. Zeta taps do not beat a standard propagator here, and the
  non-backtracking channel adds nothing measurable on this homophilous graph (consistent with NBSC's conclusion).
* Learnable taps beat frozen taps by ~2 points (n=5; differences of this size are near the seed noise for the graph-only rows).
* Stabilisation matters in deep stacks: at 8 layers LayerNorm + cap lifts SZHN from 0.534 to 0.692, but it still trails GCN.
  At 4 layers SZHN leads GCN by ~2.5 points, but SZHN has a skip branch and GCN does not, and LayerNorm and cap were toggled together,
  so this is not an attribution of the gain to either.
* On the small synthetic planted benchmark in the demo, GCN (1.00) also beats SZHN graph-only (0.64) and full (0.71); only SZHN + spectral projection ties it (1.00).
* Only Cora was run for these tables; Citeseer/PubMed were not benchmarked. Selection is by validation accuracy.

## Honest scope notes

* **The Riemann hypothesis is open.** Nothing here proves or assumes it. The critical line is used
  only as an initialisation / optional anchor; the zeros are verified numerically, not derived.
* The "Riemann graph hypothesis" implemented is the Ramanujan criterion for **regular** graphs.
  The network's graphs are irregular, so there the Ihara machinery is used for its non-backtracking
  walk matrices, not for a pole test.
* The network consumes the **clique expansion**; the Lovasz energy and its bounds are tested but
  not used for training.
* Measured results above include a GCN baseline and ablations; they do not support a claim that SZHN beats GCN.
* Transductive; scales to a few thousand nodes on CPU (Cora trains in about 10 s per run).

## License

SZHN is free software under the **GNU Affero General Public License, version 3 or (at your option)
any later version** (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).

Copyright (C) 2026 [COPYRIGHT HOLDER]

This program is free software: you can redistribute it and/or modify it under the terms of the GNU
Affero General Public License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; without even
the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the license for details.

Note: AGPL section 13 requires that if you run a modified version as a network service, you offer its
users the corresponding source code.
