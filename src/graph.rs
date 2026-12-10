//! Section 2 of the axioms: the graph Laplacian L = D - A and its variants.

use crate::linalg::Mat;

/// Finite undirected (possibly weighted) graph with a dense symmetric adjacency matrix.
#[derive(Clone, Debug)]
pub struct Graph {
    pub n: usize,
    pub a: Mat,
}

impl Graph {
    pub fn from_adjacency(mut a: Mat) -> Self {
        assert_eq!(a.r, a.c);
        assert!(a.is_symmetric(1e-12), "adjacency must be symmetric");
        for i in 0..a.r {
            a[(i, i)] = 0.0;
        }
        Graph { n: a.r, a }
    }

    pub fn from_edges(n: usize, edges: &[(usize, usize)]) -> Self {
        let mut a = Mat::zeros(n, n);
        for &(i, j) in edges {
            if i != j {
                a[(i, j)] = 1.0;
                a[(j, i)] = 1.0;
            }
        }
        Graph { n, a }
    }

    pub fn from_weighted_edges(n: usize, edges: &[(usize, usize, f64)]) -> Self {
        let mut a = Mat::zeros(n, n);
        for &(i, j, w) in edges {
            if i != j {
                a[(i, j)] += w;
                a[(j, i)] += w;
            }
        }
        Graph { n, a }
    }

    // ---- named graphs used by tests and examples
    pub fn complete(n: usize) -> Self {
        let mut e = vec![];
        for i in 0..n {
            for j in (i + 1)..n {
                e.push((i, j));
            }
        }
        Graph::from_edges(n, &e)
    }

    pub fn cycle(n: usize) -> Self {
        let e: Vec<_> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        Graph::from_edges(n, &e)
    }

    pub fn path(n: usize) -> Self {
        let e: Vec<_> = (0..n - 1).map(|i| (i, i + 1)).collect();
        Graph::from_edges(n, &e)
    }

    pub fn petersen() -> Self {
        let mut e = vec![];
        for i in 0..5 {
            e.push((i, (i + 1) % 5));
            e.push((5 + i, 5 + (i + 2) % 5));
            e.push((i, 5 + i));
        }
        Graph::from_edges(10, &e)
    }

    /// Circular ladder C_k x K_2 (3-regular on 2k vertices).
    pub fn circular_ladder(k: usize) -> Self {
        let mut e = vec![];
        for i in 0..k {
            e.push((i, (i + 1) % k));
            e.push((k + i, k + (i + 1) % k));
            e.push((i, k + i));
        }
        Graph::from_edges(2 * k, &e)
    }

    // ---- basic quantities
    pub fn degrees(&self) -> Vec<f64> {
        self.a.row_sums()
    }

    pub fn volume(&self) -> f64 {
        self.degrees().iter().sum()
    }

    /// Combinatorial Laplacian L = D - A.
    pub fn laplacian(&self) -> Mat {
        let d = self.degrees();
        Mat::from_fn(self.n, self.n, |i, j| if i == j { d[i] - self.a[(i, j)] } else { -self.a[(i, j)] })
    }

    /// Symmetric normalised Laplacian I - D^{-1/2} A D^{-1/2} (eigenvalues in [0, 2]).
    pub fn sym_laplacian(&self) -> Mat {
        let d = self.degrees();
        let s: Vec<f64> = d.iter().map(|&x| if x > 0.0 { 1.0 / x.sqrt() } else { 0.0 }).collect();
        Mat::from_fn(self.n, self.n, |i, j| {
            let id = if i == j { 1.0 } else { 0.0 };
            id - s[i] * self.a[(i, j)] * s[j]
        })
    }

    /// Random-walk Laplacian I - D^{-1} A.
    pub fn rw_laplacian(&self) -> Mat {
        let d = self.degrees();
        Mat::from_fn(self.n, self.n, |i, j| {
            let id = if i == j { 1.0 } else { 0.0 };
            let inv = if d[i] > 0.0 { 1.0 / d[i] } else { 0.0 };
            id - inv * self.a[(i, j)]
        })
    }

    /// Sum over edges {i,j} of w_ij (x_i - x_j)^2 (the Dirichlet energy).
    pub fn dirichlet_energy(&self, x: &[f64]) -> f64 {
        let mut e = 0.0;
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                let w = self.a[(i, j)];
                if w != 0.0 {
                    e += w * (x[i] - x[j]) * (x[i] - x[j]);
                }
            }
        }
        e
    }

    /// x^T L x computed from the matrix (compare with `dirichlet_energy`).
    pub fn quad_form(&self, x: &[f64]) -> f64 {
        let l = self.laplacian();
        let lx = l.matvec(x);
        x.iter().zip(&lx).map(|(a, b)| a * b).sum()
    }

    /// Number of connected components (support of the adjacency matrix).
    pub fn num_components(&self) -> usize {
        let mut seen = vec![false; self.n];
        let mut comps = 0;
        for s in 0..self.n {
            if seen[s] {
                continue;
            }
            comps += 1;
            let mut stack = vec![s];
            seen[s] = true;
            while let Some(u) = stack.pop() {
                for v in 0..self.n {
                    if !seen[v] && self.a[(u, v)] > 0.0 {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
        }
        comps
    }

    /// Edges {i<j} with positive weight.
    pub fn support_edges(&self) -> Vec<(usize, usize)> {
        let mut e = vec![];
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                if self.a[(i, j)] > 0.0 {
                    e.push((i, j));
                }
            }
        }
        e
    }

    /// Some(d) if the graph is simple (0/1 weights) and d-regular.
    pub fn regular_degree(&self) -> Option<usize> {
        if !self.a.d.iter().all(|&x| x == 0.0 || x == 1.0) {
            return None;
        }
        let d = self.degrees();
        if d.iter().all(|&x| x == d[0]) {
            Some(d[0] as usize)
        } else {
            None
        }
    }

    /// (cut weight |dS|, vol(S), vol(V \ S)) for the vertex set `in_s`.
    pub fn cut_and_vols(&self, in_s: &[bool]) -> (f64, f64, f64) {
        let d = self.degrees();
        let (mut cut, mut vs, mut vc) = (0.0, 0.0, 0.0);
        for i in 0..self.n {
            if in_s[i] {
                vs += d[i];
            } else {
                vc += d[i];
            }
            for j in (i + 1)..self.n {
                if in_s[i] != in_s[j] {
                    cut += self.a[(i, j)];
                }
            }
        }
        (cut, vs, vc)
    }

    /// phi(S) = |dS| / min(vol S, vol S^c).
    pub fn conductance_of(&self, in_s: &[bool]) -> f64 {
        let (cut, vs, vc) = self.cut_and_vols(in_s);
        let m = vs.min(vc);
        if m > 0.0 {
            cut / m
        } else {
            f64::INFINITY
        }
    }

    /// Exact graph conductance by brute force over all subsets (n <= 20).
    pub fn exact_conductance(&self) -> f64 {
        assert!(self.n <= 20, "exact conductance is exponential");
        let mut best = f64::INFINITY;
        let total = 1usize << self.n;
        for mask in 1..(total - 1) {
            let s: Vec<bool> = (0..self.n).map(|i| (mask >> i) & 1 == 1).collect();
            best = best.min(self.conductance_of(&s));
        }
        best
    }
}
