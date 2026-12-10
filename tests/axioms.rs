//! Tests that tie every section of the axioms document to a numerical check.

use szhn::graph::Graph;
use szhn::hilbert::{ComplexHilbert, RealHilbert};
use szhn::hypergraph::Hypergraph;
use szhn::ihara::*;
use szhn::linalg::{jacobi_eigh, Complex, Mat};
use szhn::rng::Rng;
use szhn::spectral::*;
use szhn::zeta::*;

fn random_graph(n: usize, p: f64, rng: &mut Rng) -> Graph {
    let mut e = vec![];
    for i in 0..n {
        for j in (i + 1)..n {
            if rng.uniform() < p {
                e.push((i, j));
            }
        }
    }
    Graph::from_edges(n, &e)
}

// ------------------------------------------------------------- 1. Hilbert space

#[test]
fn jacobi_reconstructs_matrix() {
    let mut rng = Rng::new(1);
    let n = 12;
    let mut a = Mat::from_fn(n, n, |_, _| rng.normal());
    a = a.plus(&a.t());
    let (vals, vecs) = jacobi_eigh(&a);
    let rec = vecs.matmul(&Mat::diag(&vals)).matmul(&vecs.t());
    assert!(rec.max_abs_diff(&a) < 1e-9);
    assert!(vecs.t().matmul(&vecs).max_abs_diff(&Mat::identity(n)) < 1e-9);
    assert!(vals.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn real_hilbert_axioms_hold() {
    let mut rng = Rng::new(2);
    let h = RealHilbert::weighted((1..=9).map(|i| i as f64 * 0.7).collect());
    let rep = h.check_axioms(&mut rng, 200);
    assert!(rep.passes(1e-9), "{:?}", rep);
    assert!(rep.min_self_inner > 0.0);
}

#[test]
fn complex_hilbert_axioms_hold() {
    let mut rng = Rng::new(3);
    let h = ComplexHilbert::weighted(vec![0.5, 1.0, 2.0, 3.5, 1.25, 0.8]);
    let rep = h.check_axioms(&mut rng, 200);
    assert!(rep.passes(1e-9), "{:?}", rep);
}

#[test]
fn gram_schmidt_and_parseval() {
    let mut rng = Rng::new(4);
    let n = 8;
    let h = RealHilbert::weighted((0..n).map(|i| 1.0 + i as f64).collect());
    let vs: Vec<Vec<f64>> = (0..n).map(|_| rng.normal_vec(n)).collect();
    let onb = h.gram_schmidt(&vs);
    assert_eq!(onb.len(), n);
    for i in 0..n {
        for j in 0..n {
            let ip = h.inner(&onb[i], &onb[j]);
            assert!((ip - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9);
        }
    }
    let x = rng.normal_vec(n);
    assert!(h.parseval_residual(&x, &onb) < 1e-9); // complete basis => Parseval
    let partial = h.project(&x, &onb[..3]);
    let resid: Vec<f64> = x.iter().zip(&partial).map(|(a, b)| a - b).collect();
    for e in &onb[..3] {
        assert!(h.inner(&resid, e).abs() < 1e-9); // projection leaves an orthogonal remainder
    }
}

#[test]
fn rw_laplacian_is_self_adjoint_in_degree_weighted_space() {
    let mut rng = Rng::new(5);
    let g = Graph::petersen();
    // ladder has non-uniform structure too; use an irregular graph for a real test
    let irregular = Graph::from_edges(7, &[(0, 1), (0, 2), (0, 3), (1, 2), (3, 4), (4, 5), (5, 6), (4, 6), (2, 6)]);
    for graph in [&g, &irregular] {
        let d = graph.degrees();
        let l = graph.rw_laplacian();
        let weighted = RealHilbert::weighted(d.clone());
        assert!(weighted.self_adjoint_residual(&l, &mut rng, 100) < 1e-10);
    }
    // ...but NOT self-adjoint in the plain Euclidean space for the irregular graph
    let d = irregular.degrees();
    let _ = d;
    let eucl = RealHilbert::euclidean(7);
    assert!(eucl.self_adjoint_residual(&irregular.rw_laplacian(), &mut rng, 100) > 1e-3);
}

// ------------------------------------------------------------ 2. Graph Laplacian

#[test]
fn laplacian_structural_properties() {
    let mut rng = Rng::new(6);
    for trial in 0..5 {
        let g = random_graph(14, 0.3, &mut rng);
        let l = g.laplacian();
        assert!(l.is_symmetric(1e-12));
        // L 1 = 0
        let ones = vec![1.0; g.n];
        assert!(l.matvec(&ones).iter().all(|v| v.abs() < 1e-12), "trial {trial}");
        // x^T L x = sum w (xi - xj)^2 >= 0
        for _ in 0..20 {
            let x = rng.normal_vec(g.n);
            let q = g.quad_form(&x);
            assert!((q - g.dirichlet_energy(&x)).abs() < 1e-9);
            assert!(q >= -1e-12);
        }
        // nullity = number of connected components
        let spec = Spectrum::of(&l);
        assert_eq!(spec.nullity(1e-9), g.num_components(), "trial {trial}");
    }
}

#[test]
fn weighted_energy_identity() {
    let g = Graph::from_weighted_edges(5, &[(0, 1, 2.0), (1, 2, 0.5), (2, 3, 3.0), (3, 4, 1.5), (0, 4, 0.25)]);
    let mut rng = Rng::new(7);
    let x = rng.normal_vec(5);
    assert!((g.quad_form(&x) - g.dirichlet_energy(&x)).abs() < 1e-12);
}

#[test]
fn normalised_laplacian_spectra() {
    let g = Graph::cycle(8); // bipartite => max eigenvalue exactly 2
    let s = Spectrum::of(&g.sym_laplacian());
    assert!(s.values[0].abs() < 1e-10);
    assert!(s.values.iter().all(|&v| v >= -1e-10 && v <= 2.0 + 1e-10));
    assert!((s.values.last().unwrap() - 2.0).abs() < 1e-9);
    // L_rw is similar to L_sym: same spectrum
    let rw = Spectrum::of(&g.sym_laplacian());
    let l = g.rw_laplacian();
    // trace(L_rw) = sum eigenvalues
    assert!((l.trace() - rw.values.iter().sum::<f64>()).abs() < 1e-9);
}

// --------------------------------------------------------------- 3. Fiedler value

#[test]
fn fiedler_positive_iff_connected() {
    let connected = Graph::path(6);
    assert!(fiedler_value(&connected) > 1e-6);
    let two = Graph::from_edges(6, &[(0, 1), (1, 2), (3, 4), (4, 5)]);
    assert!(fiedler_value(&two).abs() < 1e-9);
}

#[test]
fn fiedler_closed_forms() {
    // path P_n: lambda_2 = 2 - 2 cos(pi / n); complete K_n: lambda_2 = n
    for n in [4usize, 7, 12] {
        let exp = 2.0 - 2.0 * (std::f64::consts::PI / n as f64).cos();
        assert!((fiedler_value(&Graph::path(n)) - exp).abs() < 1e-9);
    }
    for n in [3usize, 5, 9] {
        assert!((fiedler_value(&Graph::complete(n)) - n as f64).abs() < 1e-9);
    }
}

#[test]
fn fiedler_variational_lower_bound() {
    let mut rng = Rng::new(8);
    let g = random_graph(16, 0.35, &mut rng);
    assert!(g.num_components() == 1);
    assert!(variational_gap(&g, &mut rng, 500) >= -1e-9);
    // the Fiedler vector attains the minimum
    let (lam2, v2) = fiedler(&g);
    assert!((rayleigh(&g.laplacian(), &v2) - lam2).abs() < 1e-9);
}

// ------------------------------------------------------------------- 4. Cheeger

#[test]
fn cheeger_sandwich_on_many_graphs() {
    let mut rng = Rng::new(9);
    let mut graphs = vec![
        Graph::petersen(),
        Graph::cycle(10),
        Graph::path(9),
        Graph::complete(6),
        Graph::circular_ladder(6),
    ];
    for _ in 0..8 {
        let g = random_graph(12, 0.3, &mut rng);
        if g.num_components() == 1 {
            graphs.push(g);
        }
    }
    for g in &graphs {
        let rep = cheeger_report(g);
        assert!(rep.holds, "Cheeger sandwich failed: {:?}", rep);
        assert!(rep.phi_exact.is_some() || g.n > 16);
    }
}

#[test]
fn cheeger_regular_combinatorial_form() {
    for g in [Graph::petersen(), Graph::circular_ladder(7), Graph::complete(7)] {
        let (lo, hi, _) = regular_cheeger_bounds(&g).unwrap();
        let phi = g.exact_conductance().min(f64::INFINITY);
        if g.n <= 14 {
            assert!(phi >= lo - 1e-9 && phi <= hi + 1e-9, "{lo} {phi} {hi}");
        }
    }
}

#[test]
fn fiedler_sweep_recovers_planted_bisection() {
    // two dense blocks, a few cross edges
    let mut rng = Rng::new(10);
    let n = 20;
    let mut e = vec![];
    for i in 0..n {
        for j in (i + 1)..n {
            let same = (i < n / 2) == (j < n / 2);
            if rng.uniform() < if same { 0.7 } else { 0.03 } {
                e.push((i, j));
            }
        }
    }
    let g = Graph::from_edges(n, &e);
    assert_eq!(g.num_components(), 1);
    let rep = cheeger_report(&g);
    let side0 = rep.set[0];
    let correct = (0..n).filter(|&i| (rep.set[i] == side0) == (i < n / 2)).count();
    assert!(correct == n, "sweep cut did not recover the planted bisection");
}

// ------------------------------------------------------------ 5. Spectral hypergraphs

fn random_hypergraph(n: usize, m: usize, rng: &mut Rng) -> Hypergraph {
    let mut h = Hypergraph::new(n);
    let all: Vec<usize> = (0..n).collect();
    for _ in 0..m {
        let k = 2 + rng.below(5);
        h.add_edge(rng.choose_distinct(&all, k), 0.5 + rng.uniform());
    }
    h
}

#[test]
fn clique_energy_is_bounded_by_lovasz_energy() {
    let mut rng = Rng::new(11);
    let h = random_hypergraph(20, 30, &mut rng);
    for _ in 0..100 {
        let x = rng.normal_vec(20);
        let (lo, mid, up) = h.distortion_bounds(&x);
        assert!(lo <= mid + 1e-9 && mid <= up + 1e-9, "{lo} {mid} {up}");
    }
    // 2-uniform hypergraph == graph: clique energy equals Lovasz energy exactly
    let mut g2 = Hypergraph::new(6);
    for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)] {
        g2.add_edge(vec![a, b], 1.0);
    }
    let x = rng.normal_vec(6);
    assert!((g2.lovasz_energy(&x) - g2.clique_expansion().dirichlet_energy(&x)).abs() < 1e-12);
}

#[test]
fn hypergraph_components_match_zero_eigenvalues() {
    let mut h = Hypergraph::new(9);
    h.add_edge(vec![0, 1, 2], 1.0);
    h.add_edge(vec![2, 3], 1.0);
    h.add_edge(vec![4, 5, 6], 1.0);
    h.add_edge(vec![7, 8], 1.0);
    assert_eq!(h.num_components(), 3);
    let nul = Spectrum::of(&h.clique_expansion().laplacian()).nullity(1e-9);
    assert_eq!(nul, 3);
    // star expansion sees the same vertex components (edge-nodes attach to their vertices)
    assert_eq!(h.star_expansion().num_components(), 3);
}

// ----------------------------------------------- 6. Ihara zeta / graph "Riemann hypothesis"

#[test]
fn nb_walk_recurrence_matches_bruteforce() {
    let g = Graph::from_edges(8, &[(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 3), (6, 7), (1, 7)]);
    let adj = support_adjacency(&g);
    let mats = nb_walk_matrices(&adj, 6);
    for k in 0..=6 {
        let brute = count_nb_walks_bruteforce(&adj, k);
        assert!(mats[k].max_abs_diff(&brute) < 1e-9, "k = {k}");
        assert!(mats[k].is_symmetric(1e-9));
    }
}

#[test]
fn ihara_bass_identity() {
    let samples = [
        Complex::new(0.10, 0.05),
        Complex::new(-0.07, 0.12),
        Complex::new(0.02, -0.15),
        Complex::new(0.2, 0.0),
    ];
    let irregular = Graph::from_edges(7, &[(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (4, 6)]);
    for g in [Graph::petersen(), Graph::complete(5), Graph::circular_ladder(5), irregular] {
        let err = check_ihara_bass(&g, &samples);
        assert!(err < 1e-9, "Ihara-Bass mismatch {err}");
    }
}

#[test]
fn ramanujan_graphs_satisfy_graph_riemann_hypothesis() {
    for g in [Graph::petersen(), Graph::complete(5), Graph::circular_ladder(6)] {
        let r = ramanujan_report(&g).unwrap();
        assert!(r.is_ramanujan, "{:?}", r);
        assert!(r.all_poles_on_circle);
    }
    // long circular ladder: lambda_2 = 1 + 2cos(2pi/k) -> 3 > 2 sqrt(2): NOT Ramanujan
    let r = ramanujan_report(&Graph::circular_ladder(40)).unwrap();
    assert!(!r.is_ramanujan && !r.all_poles_on_circle, "{:?}", r);
    assert!(r.max_nontrivial > r.bound);
}

// ------------------------------------------------------------- 7. Riemann zeta

#[test]
fn zeta_values_and_zeros() {
    let pi2_6 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
    let z2 = zeta_borwein(Complex::new(2.0, 0.0), 40);
    assert!((z2.re - pi2_6).abs() < 1e-12 && z2.im.abs() < 1e-12);
    let zh = zeta_borwein(Complex::new(0.5, 0.0), 40);
    assert!((zh.re - (-1.4603545088095868)).abs() < 1e-10);
    // first five non-trivial zeros lie (numerically) on Re(s) = 1/2
    for &t in &ZETA_ZERO_IM {
        let z = zeta_borwein(Complex::new(0.5, t), 60);
        assert!(z.abs() < 1e-7, "|zeta(1/2 + {t} i)| = {}", z.abs());
    }
    // and are not zeros off the line
    assert!(zeta_borwein(Complex::new(0.7, ZETA_ZERO_IM[0]), 60).abs() > 1e-2);
}

#[test]
fn euler_product_equals_dirichlet_series_for_re_s_gt_1() {
    let s = Complex::new(2.5, 1.0);
    let series = zeta_dirichlet_partial(s, 20000);
    let product = zeta_euler_partial(s, 20000);
    let exact = zeta_borwein(s, 40);
    assert!((series - exact).abs() < 1e-6);
    assert!((product - exact).abs() < 1e-6);
}

#[test]
fn dirichlet_coefficient_derivatives_match_finite_differences() {
    let (sigma, t) = (0.63, 9.4);
    let h = 1e-6;
    for n in 1..8usize {
        let (_, ds, dt) = dirichlet_coeff(n, sigma, t);
        let ns = (dirichlet_coeff(n, sigma + h, t).0 - dirichlet_coeff(n, sigma - h, t).0) / (2.0 * h);
        let nt = (dirichlet_coeff(n, sigma, t + h).0 - dirichlet_coeff(n, sigma, t - h).0) / (2.0 * h);
        assert!((ds - ns).abs() < 1e-7 && (dt - nt).abs() < 1e-7);
    }
}
