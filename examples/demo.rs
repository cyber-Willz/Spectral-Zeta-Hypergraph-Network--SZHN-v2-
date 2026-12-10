//! End-to-end demonstration: verify the axioms, certify the graph, train the network.
//!
//!     cargo run --release --example demo

use szhn::data::planted;
use szhn::graph::Graph;
use szhn::hilbert::{ComplexHilbert, RealHilbert};
use szhn::ihara::{check_ihara_bass, ramanujan_report};
use szhn::linalg::Complex;
use szhn::network::*;
use szhn::rng::Rng;
use szhn::spectral::{cheeger_report, fiedler_value};
use szhn::zeta::{zeta_borwein, ZETA_ZERO_IM};

fn main() {
    println!("{} - {} v{}\n", szhn::NAME, szhn::FULL_NAME, szhn::VERSION);
    let mut rng = Rng::new(2026);

    println!("== 1. Hilbert space axioms (residuals, should be ~1e-15) ==");
    let hr = RealHilbert::weighted((1..=12).map(|i| 0.5 + i as f64 * 0.3).collect());
    let rep = hr.check_axioms(&mut rng, 300);
    println!("  real    l2(V,w): max residual {:.2e}, min <x,x> = {:.3}", rep.max_residual(), rep.min_self_inner);
    let hc = ComplexHilbert::weighted(vec![0.5, 1.0, 2.0, 3.5, 1.25, 0.8]);
    let rep = hc.check_axioms(&mut rng, 300);
    println!("  complex l2(V,w): max residual {:.2e}, min <x,x> = {:.3}", rep.max_residual(), rep.min_self_inner);

    println!("\n== 2-4. Laplacian / Fiedler / Cheeger on a planted 2-community hypergraph ==");
    let two = planted(60, 2, 120, 0.9, 4, 1.0, &mut rng);
    let g2 = two.hg.clique_expansion();
    let cr = cheeger_report(&g2);
    let side0 = cr.set[0];
    let agree = (0..60).filter(|&i| (cr.set[i] == side0) == (two.labels[i] == two.labels[0])).count();
    println!("  components = {}, Fiedler lambda_2 = {:.4}", g2.num_components(), fiedler_value(&g2));
    println!(
        "  Cheeger: mu_2/2 = {:.4} <= phi_sweep = {:.4} <= sqrt(2 mu_2) = {:.4}  (holds: {})",
        cr.lower, cr.phi_sweep, cr.upper, cr.holds
    );
    println!("  unsupervised Fiedler sweep cut recovers {}/60 planted labels", agree);

    println!("\n== 6. Ihara zeta / graph 'Riemann hypothesis' ==");
    let samples = [Complex::new(0.10, 0.05), Complex::new(-0.07, 0.12), Complex::new(0.02, -0.15)];
    let pet = Graph::petersen();
    println!("  Ihara-Bass residual on Petersen: {:.2e}", check_ihara_bass(&pet, &samples));
    for (name, g) in [("Petersen", Graph::petersen()), ("ladder C_6 x K_2", Graph::circular_ladder(6)), ("ladder C_40 x K_2", Graph::circular_ladder(40))] {
        let r = ramanujan_report(&g).unwrap();
        println!(
            "  {name:<18} d={} max|lambda|={:.3} vs 2sqrt(d-1)={:.3} -> Ramanujan: {}, poles on |u|=1/sqrt(d-1): {}",
            r.degree, r.max_nontrivial, r.bound, r.is_ramanujan, r.all_poles_on_circle
        );
    }

    println!("\n== 7. Riemann zeta (numerical, not a proof of anything) ==");
    for &t in ZETA_ZERO_IM.iter().take(3) {
        println!("  |zeta(1/2 + {:.6}i)| = {:.2e}", t, zeta_borwein(Complex::new(0.5, t), 60).abs());
    }

    println!("\n== Training: 3-class planted hypergraph, weak features, ~10% labels ==");
    let n = 150;
    let data = planted(n, 3, 260, 0.85, 16, 0.8, &mut rng);
    println!(
        "  n={} hyperedges={} train/val/test = {}/{}/{}",
        n,
        data.hg.num_edges(),
        data.split.train.len(),
        data.split.val.len(),
        data.split.test.len()
    );
    let tc = TrainConfig { epochs: 250, lr: 0.02, weight_decay: 1e-3 };
    let seeds = [1u64, 2, 3, 4, 5];
    let stat = |v: &Vec<f64>| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|a| (a - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        (m, sd)
    };
    let methods: Vec<(&str, Box<dyn Fn(u64) -> NetConfig>)> = vec![
        ("MLP baseline (no graph)", Box::new(|s| NetConfig { seed: s, ..NetConfig::mlp(16, vec![24], 3) })),
        ("GCN (Kipf-Welling)", Box::new(|s| NetConfig { seed: s, ..NetConfig::gcn(16, vec![24], 3) })),
        ("SZHN graph-only", Box::new(|s| NetConfig { seed: s, ..NetConfig::szhn_graph_only(16, vec![24], 3, 3, 2) })),
        ("SZHN full (graph + non-backtracking)", Box::new(|s| NetConfig { seed: s, ..NetConfig::szhn(16, vec![24], 3, 3, 2) })),
        (
            "SZHN full + spectral projection q=6",
            Box::new(|s| NetConfig { seed: s, proj_dim: Some(6), ..NetConfig::szhn(16, vec![24], 3, 3, 2) }),
        ),
    ];
    for (name, make) in &methods {
        let accs: Vec<f64> = seeds
            .iter()
            .map(|&s| Szhn::build(make(s), &data.hg).train(&data, &tc).test_acc)
            .collect();
        let (m, sd) = stat(&accs);
        println!("  {name:<40} test acc {m:.3} +- {sd:.3}  (5 seeds)");
    }

    // Inspect one trained model
    let mut net = Szhn::build(NetConfig { seed: 1, ..NetConfig::szhn(16, vec![24], 3, 3, 2) }, &data.hg);
    let rep = net.train(&data, &tc);
    println!("\n  seed-1 SZHN: best epoch {}, val {:.3}, test {:.3}", rep.best_epoch, rep.val_acc, rep.test_acc);
    println!("  learned Dirichlet exponents s = sigma + i t per head (layer 1):");
    for (fam, s, t) in &net.zeta_parameters()[0] {
        println!("    {:<16} sigma = {:+.3}  t = {:+.3}", format!("{:?}", fam), s, t);
    }
    if let Some(mu2) = net.ops.mu2 {
        println!("  hidden-layer Rayleigh quotient R(H); R(H_perp) must be >= mu_2 = {mu2:.4}:");
        for (r, rp) in net.energy_diagnostics(&data.x) {
            let rp = rp.unwrap();
            println!("    R = {r:.4}, R_perp = {rp:.4}  (certificate holds: {})", rp >= mu2 - 1e-9);
        }
    }
}
