//! Section 6 of the axioms: the "Riemann graph hypothesis" via the Ihara zeta function.
//!
//! For a finite simple graph G with n vertices and m edges:
//!   zeta_G(u)^{-1} = det(I - u B)                               (B = Hashimoto edge matrix, 2m x 2m)
//!                  = (1 - u^2)^{m-n} det(I - uA + u^2 (D - I))   (Ihara-Bass)
//! For a d-regular graph the poles lie on the circle |u| = 1/sqrt(d-1) exactly
//! when G is Ramanujan (all non-trivial adjacency eigenvalues satisfy
//! |lambda| <= 2 sqrt(d-1)) -- the graph analogue of Re(s) = 1/2.
//!
//! The network additionally uses the non-backtracking walk matrices A_k
//! (A_k[i][j] = number of non-backtracking walks of length k from i to j) as a
//! second propagation channel.

use crate::graph::Graph;
use crate::linalg::{CMat, Complex, Mat};
use crate::spectral::Spectrum;

/// 0/1 adjacency of the support of `g` (weights discarded).
pub fn support_adjacency(g: &Graph) -> Mat {
    g.a.map(|x| if x > 0.0 { 1.0 } else { 0.0 })
}

/// All 2m directed edges (u -> v), in a fixed order.
pub fn directed_edges(g: &Graph) -> Vec<(usize, usize)> {
    let mut e = vec![];
    for u in 0..g.n {
        for v in 0..g.n {
            if g.a[(u, v)] > 0.0 {
                e.push((u, v));
            }
        }
    }
    e
}

/// Hashimoto non-backtracking edge matrix: B[(u,v),(v,w)] = 1 iff w != u.
pub fn hashimoto(g: &Graph) -> Mat {
    let de = directed_edges(g);
    let m2 = de.len();
    let mut index = vec![usize::MAX; g.n * g.n];
    for (k, &(u, v)) in de.iter().enumerate() {
        index[u * g.n + v] = k;
    }
    let mut b = Mat::zeros(m2, m2);
    for (k, &(u, v)) in de.iter().enumerate() {
        for w in 0..g.n {
            if g.a[(v, w)] > 0.0 && w != u {
                b[(k, index[v * g.n + w])] = 1.0;
            }
        }
    }
    b
}

/// det(I - uB), computed directly from the Hashimoto matrix.
pub fn zeta_inverse_direct(g: &Graph, u: Complex) -> Complex {
    let b = hashimoto(g);
    let n = b.r;
    let mut m = CMat::identity(n);
    for i in 0..n {
        for j in 0..n {
            m.d[i * n + j] = m.d[i * n + j] - Complex::new(b[(i, j)], 0.0) * u;
        }
    }
    m.det()
}

/// (1 - u^2)^{m-n} det(I - uA + u^2 (D - I)) via the Ihara-Bass formula.
pub fn zeta_inverse_bass(g: &Graph, u: Complex) -> Complex {
    let a = support_adjacency(g);
    let deg = a.row_sums();
    let n = g.n;
    let m = (a.d.iter().sum::<f64>() / 2.0).round() as i64;
    let u2 = u * u;
    let mut mat = CMat::identity(n);
    for i in 0..n {
        for j in 0..n {
            let mut e = mat.d[i * n + j] - u * a[(i, j)];
            if i == j {
                e = e + u2 * (deg[i] - 1.0);
            }
            mat.d[i * n + j] = e;
        }
    }
    let pref = (Complex::ONE - u2).powi(m - n as i64);
    pref * mat.det()
}

/// Max relative discrepancy between the two determinant formulas over sample points.
pub fn check_ihara_bass(g: &Graph, samples: &[Complex]) -> f64 {
    let mut worst: f64 = 0.0;
    for &u in samples {
        let a = zeta_inverse_direct(g, u);
        let b = zeta_inverse_bass(g, u);
        worst = worst.max((a - b).abs() / (1.0 + a.abs()));
    }
    worst
}

#[derive(Clone, Debug)]
pub struct RamanujanReport {
    pub degree: usize,
    /// Largest |lambda| among adjacency eigenvalues with |lambda| < d (the non-trivial ones).
    pub max_nontrivial: f64,
    /// 2 sqrt(d - 1).
    pub bound: f64,
    pub is_ramanujan: bool,
    /// Moduli of the Ihara poles coming from non-trivial eigenvalues.
    pub pole_moduli: Vec<f64>,
    /// 1/sqrt(d-1): the "critical circle" radius.
    pub critical_radius: f64,
    /// Every non-trivial pole lies on the critical circle (the graph "Riemann hypothesis").
    pub all_poles_on_circle: bool,
}

/// Ramanujan / Ihara-RH test for a simple d-regular graph.
pub fn ramanujan_report(g: &Graph) -> Option<RamanujanReport> {
    let d = g.regular_degree()?;
    if d < 3 {
        return None;
    }
    let df = d as f64;
    let spec = Spectrum::of(&g.a);
    let mut max_nt: f64 = 0.0;
    let mut moduli = vec![];
    let crit = 1.0 / (df - 1.0).sqrt();
    for &lam in &spec.values {
        if lam.abs() >= df - 1e-9 {
            continue; // trivial eigenvalue +-d
        }
        max_nt = max_nt.max(lam.abs());
        // roots of (d-1) u^2 - lam u + 1 = 0
        let disc = lam * lam - 4.0 * (df - 1.0);
        let modulus = if disc <= 0.0 {
            crit
        } else {
            (lam.abs() - disc.sqrt()) / (2.0 * (df - 1.0)) // smaller real root
        };
        moduli.push(modulus);
    }
    let bound = 2.0 * (df - 1.0).sqrt();
    let on_circle = moduli.iter().all(|&r| (r - crit).abs() < 1e-7);
    Some(RamanujanReport {
        degree: d,
        max_nontrivial: max_nt,
        bound,
        is_ramanujan: max_nt <= bound + 1e-9,
        pole_moduli: moduli,
        critical_radius: crit,
        all_poles_on_circle: on_circle,
    })
}

/// Non-backtracking walk-count matrices A_0..A_kmax of a 0/1 adjacency matrix:
///   A_0 = I, A_1 = A, A_2 = A^2 - D, A_{k+1} = A A_k - (D - I) A_{k-1}  (k >= 2).
/// All of them are symmetric.
pub fn nb_walk_matrices(adj: &Mat, kmax: usize) -> Vec<Mat> {
    let n = adj.r;
    let deg = adj.row_sums();
    let d_mat = Mat::diag(&deg);
    let d_minus_i = Mat::from_fn(n, n, |i, j| if i == j { deg[i] - 1.0 } else { 0.0 });
    let mut out = vec![Mat::identity(n)];
    if kmax >= 1 {
        out.push(adj.clone());
    }
    if kmax >= 2 {
        out.push(adj.matmul(&out[1]).minus(&d_mat));
    }
    for k in 2..kmax {
        let next = adj.matmul(&out[k]).minus(&d_minus_i.matmul(&out[k - 1]));
        out.push(next);
    }
    out
}

/// Brute-force non-backtracking walk counts of length k (for validation).
pub fn count_nb_walks_bruteforce(adj: &Mat, k: usize) -> Mat {
    let n = adj.r;
    let mut out = Mat::zeros(n, n);
    if k == 0 {
        return Mat::identity(n);
    }
    fn dfs(adj: &Mat, start: usize, prev: usize, cur: usize, left: usize, out: &mut Mat) {
        if left == 0 {
            out[(start, cur)] += 1.0;
            return;
        }
        for nxt in 0..adj.r {
            if adj[(cur, nxt)] > 0.0 && nxt != prev {
                dfs(adj, start, cur, nxt, left - 1, out);
            }
        }
    }
    for s in 0..n {
        dfs(adj, s, usize::MAX, s, k, &mut out);
    }
    out
}
