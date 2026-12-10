//! # Spectral-Zeta Hypergraph Network (SZHN)
//!
//! A zero-dependency neural network whose structure is derived from the
//! mathematical objects in the accompanying axioms document:
//!
//! | Document section            | Module        | Role in the network                                   |
//! |-----------------------------|---------------|-------------------------------------------------------|
//! | 1. Hilbert space            | [`hilbert`]   | Feature space l2(V, d), axiom checker, spectral projection readout |
//! | 2. Graph Laplacian          | [`graph`]     | Operators, Dirichlet energy, over-smoothing diagnostics |
//! | 3. Fiedler value            | [`spectral`]  | Rayleigh >= mu_2 certificate, spectral embedding       |
//! | 4. Cheeger inequalities     | [`spectral`]  | Conductance certificate for learned partitions         |
//! | 5. Spectral hypergraphs     | [`hypergraph`]| Clique expansion carries the signal; Lovasz energy bounds |
//! | 6. "Riemann graph hypothesis" | [`ihara`]   | Non-backtracking (Hashimoto/Ihara) propagation channel; Ramanujan test |
//! | 7. Riemann hypothesis       | [`zeta`]      | Learnable Dirichlet-series filter s = sigma + it, critical-line init |
//!
//! The network itself lives in [`network`]; [`data`] generates planted-community
//! hypergraph benchmarks.

/// Short name of the system.
pub const NAME: &str = "SZHN";
/// Full name of the system.
pub const FULL_NAME: &str = "Spectral-Zeta Hypergraph Network";
/// Crate version (from Cargo.toml).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod data;
pub mod graph;
pub mod hilbert;
pub mod hypergraph;
pub mod ihara;
pub mod linalg;
pub mod network;
pub mod rng;
pub mod sparse;
pub mod spectral;
pub mod zeta;
