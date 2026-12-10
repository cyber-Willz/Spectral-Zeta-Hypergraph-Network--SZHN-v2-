//! Section 5 of the axioms: spectral hypergraph theory.
//!
//! There is no single universal hypergraph Laplacian. We implement:
//!  * the clique expansion (each hyperedge e becomes a weighted clique with
//!    pair weight w_e / (|e| - 1)) -- fast and linear, what the network uses;
//!  * the star expansion (bipartite vertex/hyperedge graph);
//!  * the Lovasz-extension energy  sum_e w_e (max_{i in e} x_i - min_{i in e} x_i)^2,
//!    the numerator of the nonlinear (p = 2) hypergraph Rayleigh quotient;
//!  * provable two-sided bounds relating the clique energy to the Lovasz
//!    energy, which quantify how much the clique expansion "distorts"
//!    multi-way cut structure.

use crate::graph::Graph;
use crate::linalg::Mat;

#[derive(Clone, Debug)]
pub struct Hypergraph {
    pub n: usize,
    pub edges: Vec<Vec<usize>>,
    pub w: Vec<f64>,
}

impl Hypergraph {
    pub fn new(n: usize) -> Self {
        Hypergraph { n, edges: vec![], w: vec![] }
    }

    pub fn add_edge(&mut self, mut verts: Vec<usize>, weight: f64) {
        verts.sort_unstable();
        verts.dedup();
        assert!(verts.iter().all(|&v| v < self.n));
        if verts.len() >= 2 {
            self.edges.push(verts);
            self.w.push(weight);
        }
    }

    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Incidence matrix H (n x m), H[v][e] = 1 if v in e.
    pub fn incidence(&self) -> Mat {
        let mut h = Mat::zeros(self.n, self.edges.len());
        for (e, vs) in self.edges.iter().enumerate() {
            for &v in vs {
                h[(v, e)] = 1.0;
            }
        }
        h
    }

    /// Weighted vertex degrees sum_{e containing v} w_e.
    pub fn degrees(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.n];
        for (e, vs) in self.edges.iter().enumerate() {
            for &v in vs {
                d[v] += self.w[e];
            }
        }
        d
    }

    /// Clique expansion: pair weight w_e / (|e| - 1).
    pub fn clique_expansion(&self) -> Graph {
        let mut a = Mat::zeros(self.n, self.n);
        for (e, vs) in self.edges.iter().enumerate() {
            let k = vs.len();
            let pw = self.w[e] / (k as f64 - 1.0);
            for x in 0..k {
                for y in (x + 1)..k {
                    a[(vs[x], vs[y])] += pw;
                    a[(vs[y], vs[x])] += pw;
                }
            }
        }
        Graph { n: self.n, a }
    }


    /// Sparse clique expansion (same weights as [`Self::clique_expansion`]) -- O(sum |e|^2) memory,
    /// no dense n x n matrix. This is what the network uses at scale.
    pub fn clique_expansion_csr(&self) -> crate::sparse::Csr {
        let mut t = Vec::new();
        for (e, vs) in self.edges.iter().enumerate() {
            let k = vs.len();
            let pw = self.w[e] / (k as f64 - 1.0);
            for x in 0..k {
                for y in (x + 1)..k {
                    t.push((vs[x], vs[y], pw));
                    t.push((vs[y], vs[x], pw));
                }
            }
        }
        crate::sparse::Csr::from_triplets(self.n, t)
    }

    /// Star expansion: n + m nodes; vertex v -- edge-node e with weight w_e / |e|.
    pub fn star_expansion(&self) -> Graph {
        let m = self.edges.len();
        let mut a = Mat::zeros(self.n + m, self.n + m);
        for (e, vs) in self.edges.iter().enumerate() {
            let w = self.w[e] / vs.len() as f64;
            for &v in vs {
                a[(v, self.n + e)] = w;
                a[(self.n + e, v)] = w;
            }
        }
        Graph { n: self.n + m, a }
    }

    /// Lovasz-extension (submodular cut) energy: sum_e w_e (max - min)^2.
    pub fn lovasz_energy(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for (e, vs) in self.edges.iter().enumerate() {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &v in vs {
                lo = lo.min(x[v]);
                hi = hi.max(x[v]);
            }
            s += self.w[e] * (hi - lo) * (hi - lo);
        }
        s
    }

    /// (lower, clique energy, upper) with, per hyperedge of size k,
    ///   w r^2/(k-1)  <=  clique energy  <=  w floor(k^2/4) r^2/(k-1),  r = max - min.
    /// Summed over hyperedges these bound the clique-expansion Dirichlet energy.
    pub fn distortion_bounds(&self, x: &[f64]) -> (f64, f64, f64) {
        let (mut lo_t, mut up_t) = (0.0, 0.0);
        for (e, vs) in self.edges.iter().enumerate() {
            let k = vs.len() as f64;
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &v in vs {
                lo = lo.min(x[v]);
                hi = hi.max(x[v]);
            }
            let r2 = (hi - lo) * (hi - lo);
            lo_t += self.w[e] * r2 / (k - 1.0);
            up_t += self.w[e] * (vs.len() * vs.len() / 4) as f64 * r2 / (k - 1.0);
        }
        (lo_t, self.clique_expansion().dirichlet_energy(x), up_t)
    }

    /// Number of connected components of the vertex set (zero-eigenvalue multiplicity).
    pub fn num_components(&self) -> usize {
        self.clique_expansion().num_components()
    }
}
