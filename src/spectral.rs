//! Sections 3 and 4 of the axioms: the Fiedler value and the Cheeger inequalities.

use crate::graph::Graph;
use crate::linalg::{jacobi_eigh, Mat};
use crate::rng::Rng;

/// Eigen-decomposition of a symmetric matrix (ascending eigenvalues, eigenvectors as columns).
#[derive(Clone, Debug)]
pub struct Spectrum {
    pub values: Vec<f64>,
    pub vectors: Mat,
}

impl Spectrum {
    pub fn of(m: &Mat) -> Self {
        let (values, vectors) = jacobi_eigh(m);
        Spectrum { values, vectors }
    }

    /// Multiplicity of eigenvalue 0 (= number of connected components for a Laplacian).
    pub fn nullity(&self, tol: f64) -> usize {
        self.values.iter().filter(|v| v.abs() <= tol).count()
    }

    pub fn vector(&self, k: usize) -> Vec<f64> {
        self.vectors.col(k)
    }
}

/// Fiedler value lambda_2 of the combinatorial Laplacian and its eigenvector.
pub fn fiedler(g: &Graph) -> (f64, Vec<f64>) {
    assert!(g.n >= 2);
    let s = Spectrum::of(&g.laplacian());
    (s.values[1], s.vector(1))
}

pub fn fiedler_value(g: &Graph) -> f64 {
    fiedler(g).0
}

/// Rayleigh quotient x^T M x / x^T x.
pub fn rayleigh(m: &Mat, x: &[f64]) -> f64 {
    let mx = m.matvec(x);
    let num: f64 = x.iter().zip(&mx).map(|(a, b)| a * b).sum();
    let den: f64 = x.iter().map(|a| a * a).sum();
    num / den
}

/// Variational characterisation check: for random x orthogonal to 1,
/// Rayleigh(x) >= lambda_2. Returns the smallest observed (Rayleigh - lambda_2); >= 0 up to rounding.
pub fn variational_gap(g: &Graph, rng: &mut Rng, samples: usize) -> f64 {
    let l = g.laplacian();
    let lam2 = fiedler_value(g);
    let mut worst = f64::INFINITY;
    for _ in 0..samples {
        let mut x = rng.normal_vec(g.n);
        let mean = x.iter().sum::<f64>() / g.n as f64;
        for v in x.iter_mut() {
            *v -= mean;
        }
        worst = worst.min(rayleigh(&l, &x) - lam2);
    }
    worst
}

/// Best sweep cut along the ordering of `f`. Returns (conductance, indicator of best set).
pub fn sweep_cut(g: &Graph, f: &[f64]) -> (f64, Vec<bool>) {
    let n = g.n;
    let deg = g.degrees();
    let vol_total: f64 = deg.iter().sum();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| f[i].partial_cmp(&f[j]).unwrap());
    let mut in_s = vec![false; n];
    let (mut cut, mut vol_s) = (0.0, 0.0);
    let mut best = f64::INFINITY;
    let mut best_k = 0;
    for (k, &v) in order.iter().enumerate().take(n.saturating_sub(1)) {
        let mut w_to_s = 0.0;
        for u in 0..n {
            if in_s[u] {
                w_to_s += g.a[(v, u)];
            }
        }
        cut += deg[v] - 2.0 * w_to_s;
        vol_s += deg[v];
        in_s[v] = true;
        let denom = vol_s.min(vol_total - vol_s);
        if denom > 0.0 {
            let phi = cut / denom;
            if phi < best {
                best = phi;
                best_k = k;
            }
        }
    }
    let mut set = vec![false; n];
    for &v in order.iter().take(best_k + 1) {
        set[v] = true;
    }
    (best, set)
}

#[derive(Clone, Debug)]
pub struct CheegerReport {
    /// Second-smallest eigenvalue of the normalised Laplacian.
    pub mu2: f64,
    /// Conductance of the best sweep cut along D^{-1/2} v_2 (an upper bound on phi(G)).
    pub phi_sweep: f64,
    /// Exact phi(G) when n <= 16 (brute force).
    pub phi_exact: Option<f64>,
    /// mu2 / 2
    pub lower: f64,
    /// sqrt(2 mu2)
    pub upper: f64,
    /// lower <= phi <= upper for every available phi.
    pub holds: bool,
    /// The sweep set that achieves `phi_sweep`.
    pub set: Vec<bool>,
}

/// Section 4: mu2/2 <= phi(G) <= sqrt(2 mu2), with the constructive sweep cut.
pub fn cheeger_report(g: &Graph) -> CheegerReport {
    let s = Spectrum::of(&g.sym_laplacian());
    let mu2 = s.values[1];
    let v2 = s.vector(1);
    let deg = g.degrees();
    let f: Vec<f64> = v2.iter().zip(&deg).map(|(v, d)| if *d > 0.0 { v / d.sqrt() } else { 0.0 }).collect();
    let (phi_sweep, set) = sweep_cut(g, &f);
    let phi_exact = if g.n <= 16 { Some(g.exact_conductance()) } else { None };
    let lower = mu2 / 2.0;
    let upper = (2.0 * mu2).max(0.0).sqrt();
    let tol = 1e-9;
    let mut holds = phi_sweep >= lower - tol && phi_sweep <= upper + tol;
    if let Some(p) = phi_exact {
        holds = holds && p >= lower - tol && p <= upper + tol && p <= phi_sweep + tol;
    }
    CheegerReport { mu2, phi_sweep, phi_exact, lower, upper, holds, set }
}

/// d-regular combinatorial form: lambda_2/(2d) <= phi <= sqrt(2 lambda_2 / d).
/// Returns (lower, upper, lambda_2) for a regular graph.
pub fn regular_cheeger_bounds(g: &Graph) -> Option<(f64, f64, f64)> {
    let d = g.regular_degree()? as f64;
    let lam2 = fiedler_value(g);
    Some((lam2 / (2.0 * d), (2.0 * lam2 / d).max(0.0).sqrt(), lam2))
}
