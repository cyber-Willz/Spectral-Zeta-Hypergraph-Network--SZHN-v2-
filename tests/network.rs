use szhn::data::{load_planetoid, planted, row_normalize, Dataset};
use szhn::graph::Graph;
use szhn::ihara::{nb_walk_matrices, support_adjacency};
use szhn::linalg::{jacobi_eigh, Mat};
use szhn::network::*;
use szhn::rng::Rng;
use szhn::sparse::Csr;

fn small_data(seed: u64) -> Dataset {
    let mut rng = Rng::new(seed);
    planted(24, 3, 30, 0.8, 5, 1.0, &mut rng)
}

fn spectral_norm(m: &Mat) -> f64 {
    let (vals, _) = jacobi_eigh(m);
    vals.iter().fold(0.0f64, |a, &v| a.max(v.abs()))
}

// ------------------------------------------------------------------- sparse

#[test]
fn csr_matches_dense() {
    let mut rng = Rng::new(1);
    let n = 9;
    let mut d = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if rng.uniform() < 0.3 {
                d[(i, j)] = rng.normal();
            }
        }
    }
    let c = Csr::from_dense(&d);
    let x = Mat::from_fn(n, 4, |_, _| rng.normal());
    assert!(c.spmm(&x).max_abs_diff(&d.matmul(&x)) < 1e-12);
    assert!(c.to_dense().max_abs_diff(&d) < 1e-15);
    // duplicates are summed
    let dup = Csr::from_triplets(3, vec![(0, 1, 1.0), (0, 1, 2.0), (2, 2, 5.0)]);
    assert_eq!(dup.nnz(), 2);
    assert!((dup.to_dense()[(0, 1)] - 3.0).abs() < 1e-15);
}

#[test]
fn transpose_free_products_match() {
    let mut rng = Rng::new(2);
    let a = Mat::from_fn(7, 5, |_, _| rng.normal());
    let b = Mat::from_fn(7, 4, |_, _| rng.normal());
    let c = Mat::from_fn(6, 5, |_, _| rng.normal());
    assert!(a.t_matmul(&b).max_abs_diff(&a.t().matmul(&b)) < 1e-12);
    assert!(a.matmul_t(&c).max_abs_diff(&a.matmul(&c.t())) < 1e-12);
}

#[test]
fn sparse_clique_expansion_matches_dense() {
    let data = small_data(3);
    let dense = data.hg.clique_expansion().a;
    assert!(data.hg.clique_expansion_csr().to_dense().max_abs_diff(&dense) < 1e-12);
}

/// The matrix-free recurrences must equal the dense operators that were verified against
/// brute-force non-backtracking walk counts in tests/axioms.rs.
#[test]
fn matrix_free_operators_match_dense_reference() {
    let data = small_data(4);
    let k = 5;
    let ops = Operators::build(&data.hg, k, OperatorOptions { cap_nb: false, proj_dim: None });
    let g = data.hg.clique_expansion();
    let n = g.n;
    let mut rng = Rng::new(5);
    let x = Mat::from_fn(n, 3, |_, _| rng.normal());

    // Graph and GcnNorm families: powers of the normalised adjacency.
    let deg = g.degrees();
    let ahat = Mat::from_fn(n, n, |i, j| g.a[(i, j)] / (deg[i] * deg[j]).sqrt());
    let sl = Mat::from_fn(n, n, |i, j| (g.a[(i, j)] + if i == j { 1.0 } else { 0.0 }) / ((deg[i] + 1.0) * (deg[j] + 1.0)).sqrt());
    for (fam, dense) in [(Family::Graph, &ahat), (Family::GcnNorm, &sl)] {
        let got = ops.propagate(fam, &x);
        let mut cur = x.clone();
        for j in 0..k {
            assert!(got[j].max_abs_diff(&cur) < 1e-10, "{fam:?} order {j}");
            cur = dense.matmul(&cur);
        }
    }

    // Non-backtracking family.
    let adj = support_adjacency(&g);
    let sdeg = adj.row_sums();
    let dbar = sdeg.iter().sum::<f64>() / n as f64;
    let s = dbar - 1.0;
    let nb = nb_walk_matrices(&adj, k - 1);
    let got = ops.propagate(Family::NonBacktracking, &x);
    for j in 0..k {
        let sc = if j == 0 { 1.0 } else { 1.0 / (dbar * s.powi(j as i32 - 1)) };
        let want = nb[j].matmul(&x).scale(sc);
        assert!(got[j].max_abs_diff(&want) < 1e-9, "NB order {j}");
    }
}

#[test]
fn operator_cap_makes_every_tap_non_expansive() {
    // A hub-and-spoke-heavy graph makes the uncapped non-backtracking taps expansive.
    let g = Graph::from_edges(
        14,
        &[(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (1, 2), (3, 4), (5, 6), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 7), (2, 9)],
    );
    let mut hg = szhn::hypergraph::Hypergraph::new(14);
    for (i, j) in g.support_edges() {
        hg.add_edge(vec![i, j], 1.0);
    }
    let k = 4;
    let uncapped = Operators::build(&hg, k, OperatorOptions { cap_nb: false, proj_dim: None });
    let capped = Operators::build(&hg, k, OperatorOptions { cap_nb: true, proj_dim: None });
    assert!(uncapped.nb_norm_precap.iter().skip(1).any(|&v| v > 1.05), "test graph should be expansive: {:?}", uncapped.nb_norm_precap);
    // exact dense norms of the capped taps
    let adj = support_adjacency(&g);
    let raw = nb_walk_matrices(&adj, k - 1);
    for j in 1..k {
        let exact = spectral_norm(&raw[j].scale(capped.nb_scale[j]));
        assert!(exact <= 1.03, "capped tap {j} has norm {exact}");
    }
    // estimator agrees with the exact norm of the uncapped tap
    let dbar = adj.row_sums().iter().sum::<f64>() / 14.0;
    for j in 1..k {
        let pre = 1.0 / (dbar * (dbar - 1.0).powi(j as i32 - 1));
        let exact = spectral_norm(&raw[j].scale(pre));
        let est = uncapped.nb_norm_precap[j];
        assert!((est - exact).abs() / exact < 0.03, "tap {j}: est {est} exact {exact}");
    }
    // Graph-family operator is non-expansive by construction
    let ahat_norm = {
        let gg = hg.clique_expansion();
        let d = gg.degrees();
        spectral_norm(&Mat::from_fn(14, 14, |i, j| gg.a[(i, j)] / (d[i] * d[j]).sqrt()))
    };
    assert!(ahat_norm <= 1.0 + 1e-9);
}

// ------------------------------------------------------------ layers / norms

#[test]
fn gcn_preset_reproduces_the_kipf_welling_layer() {
    let data = small_data(6);
    let cfg = NetConfig::gcn(5, vec![], 3); // single layer: logits = S X W + b
    let net = Szhn::build(cfg, &data.hg);
    let g = data.hg.clique_expansion();
    let n = g.n;
    let d = g.degrees();
    let s = Mat::from_fn(n, n, |i, j| (g.a[(i, j)] + if i == j { 1.0 } else { 0.0 }) / ((d[i] + 1.0) * (d[j] + 1.0)).sqrt());
    let w = &net.layers[0].heads[0].w;
    let expect = s.matmul(&data.x.matmul(w));
    let got = net.forward(&data.x, None).logits;
    assert!(got.max_abs_diff(&expect) < 1e-10);
}

#[test]
fn layer_norm_rows_are_standardised() {
    let data = small_data(7);
    let mut cfg = NetConfig::szhn(5, vec![8], 3, 3, 1);
    cfg.layer_norm = true;
    let net = Szhn::build(cfg, &data.hg);
    let f = net.forward(&data.x, None);
    let zhat = &f.caches[0].zhat;
    for i in 0..zhat.r {
        let row = zhat.row(i);
        let mean = row.iter().sum::<f64>() / row.len() as f64;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / row.len() as f64;
        assert!(mean.abs() < 1e-9 && (var - 1.0).abs() < 1e-3);
    }
}

#[test]
fn dropout_is_off_in_eval_and_deterministic_per_seed() {
    let data = small_data(8);
    let mut cfg = NetConfig::szhn(5, vec![8], 3, 3, 1);
    cfg.dropout = 0.5;
    let net = Szhn::build(cfg, &data.hg);
    let a = net.forward(&data.x, None).logits;
    let b = net.forward(&data.x, None).logits;
    assert!(a.max_abs_diff(&b) == 0.0);
    let t1 = net.forward(&data.x, Some(11)).logits;
    let t2 = net.forward(&data.x, Some(11)).logits;
    let t3 = net.forward(&data.x, Some(12)).logits;
    assert!(t1.max_abs_diff(&t2) == 0.0);
    assert!(t1.max_abs_diff(&t3) > 1e-6);
    assert!(a.max_abs_diff(&t1) > 1e-6);
}

// ----------------------------------------------------------- gradient checks

fn gradient_check(name: &str, mut net: Szhn, data: &Dataset, drop_seed: Option<u64>) {
    let mut p = net.get_params();
    let mut rng = Rng::new(99);
    for v in p.iter_mut() {
        *v += 0.05 * rng.normal(); // move sigma/t and weights off their special initial values
    }
    net.set_params(&p);
    let (_, grads) = net.loss_and_grads(&data.x, &data.labels, &data.split.train, drop_seed);
    let analytic = net.flatten_grads(&grads);
    let eps = 1e-5;
    let base = net.get_params();
    let mut worst: f64 = 0.0;
    for i in 0..base.len() {
        let mut up = base.clone();
        up[i] += eps;
        net.set_params(&up);
        let lp = net.loss_and_grads(&data.x, &data.labels, &data.split.train, drop_seed).0;
        let mut dn = base.clone();
        dn[i] -= eps;
        net.set_params(&dn);
        let lm = net.loss_and_grads(&data.x, &data.labels, &data.split.train, drop_seed).0;
        let numeric = (lp - lm) / (2.0 * eps);
        let rel = (numeric - analytic[i]).abs() / (1e-6 + numeric.abs().max(analytic[i].abs()));
        worst = worst.max(rel);
        assert!(
            rel < 1e-4 || (numeric - analytic[i]).abs() < 1e-8,
            "[{name}] param {i}: numeric {numeric} analytic {}",
            analytic[i]
        );
    }
    println!("gradient check [{name}]: {} params, worst relative error {worst:.2e}", base.len());
}

fn all_regs(mut net: Szhn) -> Szhn {
    net.reg = Regularizers { energy_tau: 5.0, energy_lambda: 0.3, zeta_anchor: 0.2 };
    net
}

#[test]
fn gradients_szhn_with_regularizers() {
    let data = small_data(21);
    let mut cfg = NetConfig::szhn(5, vec![6], 3, 4, 2);
    cfg.layer_norm = false;
    gradient_check("szhn+regs", all_regs(Szhn::build(cfg, &data.hg)), &data, None);
}

#[test]
fn gradients_szhn_with_layer_norm_two_hidden_layers() {
    let data = small_data(22);
    let cfg = NetConfig::szhn(5, vec![6, 5], 3, 3, 1);
    assert!(cfg.layer_norm);
    gradient_check("szhn+layernorm+depth3", Szhn::build(cfg, &data.hg), &data, None);
}

#[test]
fn gradients_szhn_with_dropout() {
    let data = small_data(23);
    let mut cfg = NetConfig::szhn(5, vec![7], 3, 3, 1);
    cfg.dropout = 0.4;
    gradient_check("szhn+dropout", Szhn::build(cfg, &data.hg), &data, Some(5));
}

#[test]
fn gradients_gcn_and_mlp_presets() {
    let data = small_data(24);
    let mut gcn = NetConfig::gcn(5, vec![6], 3);
    gcn.dropout = 0.3;
    gradient_check("gcn", Szhn::build(gcn, &data.hg), &data, Some(3));
    gradient_check("mlp", Szhn::build(NetConfig::mlp(5, vec![6], 3), &data.hg), &data, None);
}

#[test]
fn gradients_with_spectral_projection_and_graph_only() {
    let data = small_data(25);
    let mut cfg = NetConfig::szhn_graph_only(5, vec![6], 3, 3, 2);
    cfg.proj_dim = Some(8);
    gradient_check("graph-only+proj", Szhn::build(cfg, &data.hg), &data, None);
}

#[test]
fn frozen_zeta_taps_do_not_move_during_training() {
    let mut rng = Rng::new(30);
    let data = planted(60, 3, 90, 0.85, 8, 1.0, &mut rng);
    let cfg = NetConfig::szhn(8, vec![8], 3, 3, 2).with_frozen_zeta();
    let mut net = Szhn::build(cfg, &data.hg);
    let before = net.zeta_parameters();
    net.train(&data, &TrainConfig { epochs: 20, lr: 0.02, weight_decay: 0.0 });
    assert_eq!(before, net.zeta_parameters());
}

// -------------------------------------------------------- diagnostics / training

#[test]
fn rayleigh_certificate_never_below_fiedler_gap() {
    let data = small_data(31);
    let net = Szhn::build(NetConfig::szhn(5, vec![6], 3, 4, 2), &data.hg);
    let mu2 = net.ops.mu2.expect("small graph has a dense spectrum");
    assert!(mu2 > 0.0, "test graph should be connected");
    for (_r, rp) in net.energy_diagnostics(&data.x) {
        assert!(rp.unwrap() >= mu2 - 1e-9);
    }
}

#[test]
fn spectral_projection_is_an_orthogonal_projector() {
    let data = small_data(32);
    let mut cfg = NetConfig::szhn(5, vec![6], 3, 3, 1);
    cfg.proj_dim = Some(8);
    let net = Szhn::build(cfg, &data.hg);
    let q = net.ops.proj.as_ref().unwrap();
    assert!(q.is_symmetric(1e-9));
    assert!(q.matmul(q).max_abs_diff(q) < 1e-9);
}

#[test]
fn training_beats_chance_and_the_mlp_on_planted_hypergraphs() {
    let mut rng = Rng::new(33);
    let data = planted(90, 3, 150, 0.85, 12, 0.9, &mut rng);
    let tc = TrainConfig { epochs: 150, lr: 0.02, weight_decay: 1e-3 };
    let mut szhn = Szhn::build(NetConfig::szhn(12, vec![16], 3, 4, 2), &data.hg);
    let r = szhn.train(&data, &tc);
    assert!(r.loss_history.last().unwrap() < &r.loss_history[0]);
    let mut mlp = Szhn::build(NetConfig::mlp(12, vec![16], 3), &data.hg);
    let m = mlp.train(&data, &tc);
    assert!(r.test_acc > 0.6 && r.test_acc > m.test_acc, "szhn {} mlp {}", r.test_acc, m.test_acc);
}

#[test]
fn deep_stack_with_layer_norm_and_cap_stays_finite() {
    let mut rng = Rng::new(34);
    let data = planted(80, 3, 140, 0.85, 10, 1.0, &mut rng);
    let cfg = NetConfig::szhn(10, vec![12; 7], 3, 4, 2); // 8 layers
    let net = Szhn::build(cfg, &data.hg);
    let f = net.forward(&data.x, None);
    assert!(f.logits.d.iter().all(|v| v.is_finite()));
    for (r, _) in net.energy_diagnostics(&data.x) {
        assert!(r.is_finite() && r > 0.0);
    }
}

// --------------------------------------------------------------- data loading

#[test]
fn planetoid_loader_roundtrip() {
    let dir = std::env::temp_dir().join(format!("szhn_planetoid_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let w = |name: &str, body: &str| std::fs::write(dir.join(name), body).unwrap();
    w("t.content", "10\t1\t0\t1\tA\n20\t0\t2\t0\tB\n30\t1\t1\t1\tA\n40\t0\t0\t3\tB\n");
    w("t.cites", "10 20\n20 10\n30 20\n30 30\n10 99\n20 40\n");
    w("t.train.idx", "0\n1\n");
    w("t.val.idx", "2\n");
    w("t.test.idx", "3\n");
    let d = load_planetoid(
        &dir.join("t.content"),
        &dir.join("t.cites"),
        &dir.join("t.train.idx"),
        &dir.join("t.val.idx"),
        &dir.join("t.test.idx"),
        true,
    )
    .unwrap();
    assert_eq!(d.x.r, 4);
    assert_eq!(d.x.c, 3);
    assert_eq!(d.classes, 2);
    assert_eq!(d.labels, vec![0, 1, 0, 1]);
    // undirected dedup: (10,20) once, (30,20), (20,40); self-loop and unknown id dropped
    assert_eq!(d.hg.num_edges(), 3);
    assert_eq!(d.split.train, vec![0, 1]);
    // row-normalised features sum to 1
    for i in 0..4 {
        assert!((d.x.row(i).iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    let _ = std::fs::remove_dir_all(&dir);
    let mut m = Mat::from_vec(1, 3, vec![2.0, 2.0, 0.0]);
    row_normalize(&mut m);
    assert_eq!(m.d, vec![0.5, 0.5, 0.0]);
}

/// Runs only when SZHN_DATA_DIR points at the NBSC `data/` folder (see README).
#[test]
fn cora_planetoid_matches_published_statistics_when_available() {
    let Ok(dir) = std::env::var("SZHN_DATA_DIR") else {
        eprintln!("skipped: SZHN_DATA_DIR not set");
        return;
    };
    let d = szhn::data::load_planetoid_dir(&std::path::Path::new(&dir).join("cora_planetoid"), "cora_planetoid", true).unwrap();
    assert_eq!((d.x.r, d.x.c, d.classes), (2708, 1433, 7));
    assert_eq!((d.split.train.len(), d.split.val.len(), d.split.test.len()), (140, 500, 1000));
    assert_eq!(d.hg.num_edges(), 5278);
}

// ------------------------------------------------- wide sparse input path

fn wide_sparse_data(seed: u64, width: usize) -> Dataset {
    let mut data = small_data(seed);
    let mut rng = Rng::new(seed + 1000);
    let n = data.x.r;
    let mut x = Mat::zeros(n, width);
    for i in 0..n {
        for j in 0..width {
            if rng.uniform() < 0.06 {
                x[(i, j)] = 1.0 + rng.uniform();
            }
        }
    }
    data.x = x;
    data
}

#[test]
fn row_sparse_products_match_dense() {
    let mut rng = Rng::new(40);
    let d = {
        let mut m = Mat::zeros(10, 30);
        for v in m.d.iter_mut() {
            if rng.uniform() < 0.1 {
                *v = rng.normal();
            }
        }
        m
    };
    let rs = szhn::sparse::RowSparse::from_dense(&d);
    let w = Mat::from_fn(30, 4, |_, _| rng.normal());
    let s = Mat::from_fn(10, 4, |_, _| rng.normal());
    assert!(rs.matmul(&w).max_abs_diff(&d.matmul(&w)) < 1e-12);
    assert!(rs.t_matmul(&s).max_abs_diff(&d.t_matmul(&s)) < 1e-12);
    assert_eq!(rs.nnz(), d.d.iter().filter(|&&v| v != 0.0).count());
}

#[test]
fn sparse_input_path_forward_matches_dense_formula() {
    let data = wide_sparse_data(41, 200);
    assert!(200 >= SPARSE_INPUT_MIN_WIDTH);
    let net = Szhn::build(NetConfig::gcn(200, vec![], 3), &data.hg);
    let g = data.hg.clique_expansion();
    let n = g.n;
    let d = g.degrees();
    let s = Mat::from_fn(n, n, |i, j| (g.a[(i, j)] + if i == j { 1.0 } else { 0.0 }) / ((d[i] + 1.0) * (d[j] + 1.0)).sqrt());
    let expect = s.matmul(&data.x.matmul(&net.layers[0].heads[0].w));
    assert!(net.forward(&data.x, None).logits.max_abs_diff(&expect) < 1e-10);
}

#[test]
fn gradients_through_the_sparse_input_path_with_dropout() {
    let data = wide_sparse_data(42, 150);
    let mut cfg = NetConfig::szhn(150, vec![6], 3, 3, 1);
    cfg.dropout = 0.4;
    gradient_check("sparse-input szhn+dropout", Szhn::build(cfg, &data.hg), &data, Some(9));
    let mut gcn = NetConfig::gcn(150, vec![5], 3);
    gcn.dropout = 0.3;
    gradient_check("sparse-input gcn", Szhn::build(gcn, &data.hg), &data, Some(4));
}
