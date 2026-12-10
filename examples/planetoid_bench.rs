//! Real-data benchmark on a Planetoid citation network with the published split,
//! including a GCN baseline and ablations of every SZHN component.
//!
//!   cargo run --release --example planetoid_bench -- <data_dir> [dataset] [seeds] [epochs]
//!
//! `<data_dir>` is the folder holding `<dataset>_planetoid/<dataset>_planetoid.*`
//! (the NBSC archive's `nbsc/data`). `dataset` defaults to `cora`.
//! Every method uses the same optimiser settings (Adam lr 0.01, wd 5e-4, dropout 0.5,
//! 200 epochs, selection by validation accuracy). Nothing is tuned per method.

use std::path::Path;
use std::time::Instant;
use szhn::data::{load_planetoid_dir, Dataset};
use szhn::network::*;

fn mean_std(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let sd = (v.iter().map(|a| (a - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    (m, sd)
}

fn run(name: &str, make: &dyn Fn(u64) -> NetConfig, data: &Dataset, seeds: usize, tc: &TrainConfig) -> (f64, f64) {
    let t0 = Instant::now();
    let (mut test, mut val) = (vec![], vec![]);
    for s in 0..seeds {
        let mut cfg = make(s as u64 + 1);
        cfg.seed = s as u64 + 1;
        let mut net = Szhn::build(cfg, &data.hg);
        let r = net.train(data, tc);
        test.push(r.test_acc);
        val.push(r.val_acc);
    }
    let (tm, ts) = mean_std(&test);
    let (vm, _) = mean_std(&val);
    println!(
        "  {name:<44} test {:.3} +- {:.3}   val {:.3}   ({:.1}s/run)",
        tm,
        ts,
        vm,
        t0.elapsed().as_secs_f64() / seeds as f64
    );
    (tm, ts)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).cloned().or_else(|| std::env::var("SZHN_DATA_DIR").ok()).unwrap_or_else(|| {
        eprintln!("usage: planetoid_bench <data_dir> [cora|citeseer|pubmed] [seeds] [epochs] [main|depth|all]");
        std::process::exit(2);
    });
    let ds = args.get(2).cloned().unwrap_or_else(|| "cora".into());
    let seeds: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    let epochs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(200);
    // section: "main" (2-layer table), "depth" (depth sweep) or "all"
    let section = args.get(5).cloned().unwrap_or_else(|| "all".into());
    let name = format!("{ds}_planetoid");
    let data = load_planetoid_dir(&Path::new(&dir).join(&name), &name, true).expect("failed to load dataset");
    let fdim = data.x.c;
    let nc = data.classes;
    println!(
        "{} {} v{}: {ds}  n={} edges={} features={} classes={}  train/val/test={}/{}/{}  seeds={seeds} epochs={epochs}\n",
        szhn::NAME,
        szhn::FULL_NAME,
        szhn::VERSION,
        data.x.r,
        data.hg.num_edges(),
        fdim,
        nc,
        data.split.train.len(),
        data.split.val.len(),
        data.split.test.len()
    );
    let tc = TrainConfig { epochs, lr: 0.01, weight_decay: 5e-4 };

    // ---- operator-norm report (the NBSC lesson: rescaled non-backtracking taps can be expansive)
    let probe = Szhn::build(NetConfig::szhn(fdim, vec![16], nc, 4, 1), &data.hg);
    println!("Non-backtracking tap operator norms (||tap_j||_2, before capping):");
    for (j, v) in probe.ops.nb_norm_precap.iter().enumerate().skip(1) {
        let cap = if *v > 1.0 { 1.0 / v } else { 1.0 };
        println!("  order {j}: {v:.3}  -> cap factor {cap:.3}{}", if *v > 1.0 { "  (EXPANSIVE without the cap)" } else { "" });
    }
    println!();

    let base = |mut c: NetConfig| {
        c.dropout = 0.5;
        c
    };

    if section == "main" || section == "all" {
    println!("== 2-layer networks, hidden 16 (same optimiser settings for every method) ==");
    run("MLP (no graph)", &|_| base(NetConfig::mlp(fdim, vec![16], nc)), &data, seeds, &tc);
    run("GCN (Kipf-Welling)", &|_| base(NetConfig::gcn(fdim, vec![16], nc)), &data, seeds, &tc);
    run("SZHN graph-only, learnable zeta taps", &|_| base(NetConfig::szhn_graph_only(fdim, vec![16], nc, 3, 2)), &data, seeds, &tc);
    run("SZHN graph-only, frozen zeta taps", &|_| base(NetConfig::szhn_graph_only(fdim, vec![16], nc, 3, 2).with_frozen_zeta()), &data, seeds, &tc);
    run("SZHN full (graph + non-backtracking), learnable", &|_| base(NetConfig::szhn(fdim, vec![16], nc, 3, 2)), &data, seeds, &tc);
    run("SZHN full, frozen zeta taps", &|_| base(NetConfig::szhn(fdim, vec![16], nc, 3, 2).with_frozen_zeta()), &data, seeds, &tc);
    run(
        "SZHN full, no LayerNorm, no operator cap (v0.2-like)",
        &|_| {
            let mut c = base(NetConfig::szhn(fdim, vec![16], nc, 3, 2));
            c.layer_norm = false;
            c.cap_operators = false;
            c
        },
        &data,
        seeds,
        &tc,
    );

    }

    if section == "depth" || section == "all" {
    let deep_seeds = seeds.min(3);
    println!("\n== Depth sweep ({deep_seeds} seeds): does the stabilisation matter in deep stacks? ==");
    for layers in [4usize, 8] {
        let hid = vec![16; layers - 1];
        println!(" {layers} layers:");
        run("GCN", &|_| base(NetConfig::gcn(fdim, hid.clone(), nc)), &data, deep_seeds, &tc);
        run("SZHN full (LayerNorm + operator cap)", &|_| base(NetConfig::szhn(fdim, hid.clone(), nc, 3, 2)), &data, deep_seeds, &tc);
        run(
            "SZHN full, no LayerNorm, no cap",
            &|_| {
                let mut c = base(NetConfig::szhn(fdim, hid.clone(), nc, 3, 2));
                c.layer_norm = false;
                c.cap_operators = false;
                c
            },
            &data,
            deep_seeds,
            &tc,
        );
    }
    }
}
