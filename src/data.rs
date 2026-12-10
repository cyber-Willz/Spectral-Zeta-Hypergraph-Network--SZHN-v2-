//! Synthetic planted-community hypergraph benchmark.

use crate::hypergraph::Hypergraph;
use crate::linalg::Mat;
use crate::rng::Rng;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Split {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Dataset {
    pub hg: Hypergraph,
    pub x: Mat,
    pub labels: Vec<usize>,
    pub classes: usize,
    pub split: Split,
}

/// Planted-partition hypergraph with noisy class-dependent features.
///
/// * `n` nodes, `classes` balanced communities;
/// * `m` hyperedges of size 3..=5; each is drawn entirely inside one community
///   with probability `p_in`, otherwise uniformly over all nodes;
/// * every isolated node is attached to a small in-community hyperedge;
/// * features: `signal * mu[class] + N(0, I)` with ||mu[class]|| ~ 1, dimension `feat_dim`.
pub fn planted(
    n: usize,
    classes: usize,
    m: usize,
    p_in: f64,
    feat_dim: usize,
    signal: f64,
    rng: &mut Rng,
) -> Dataset {
    let labels: Vec<usize> = (0..n).map(|i| i % classes).collect();
    let members: Vec<Vec<usize>> =
        (0..classes).map(|c| (0..n).filter(|&i| labels[i] == c).collect()).collect();
    let all: Vec<usize> = (0..n).collect();

    let mut hg = Hypergraph::new(n);
    for _ in 0..m {
        let k = 3 + rng.below(3);
        let verts = if rng.uniform() < p_in {
            let c = rng.below(classes);
            rng.choose_distinct(&members[c], k)
        } else {
            rng.choose_distinct(&all, k)
        };
        hg.add_edge(verts, 1.0);
    }
    let mut deg_count = vec![0usize; n];
    for e in &hg.edges {
        for &v in e {
            deg_count[v] += 1;
        }
    }
    for v in 0..n {
        if deg_count[v] == 0 {
            let mut others = rng.choose_distinct(&members[labels[v]], 3);
            others.push(v);
            hg.add_edge(others, 1.0);
        }
    }

    // class prototypes
    let mus: Vec<Vec<f64>> = (0..classes)
        .map(|_| {
            let v = rng.normal_vec(feat_dim);
            let nrm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            v.iter().map(|a| a / nrm).collect()
        })
        .collect();
    let x = Mat::from_fn(n, feat_dim, |_, _| rng.normal());
    let mut x = x;
    for i in 0..n {
        for j in 0..feat_dim {
            x[(i, j)] += signal * mus[labels[i]][j];
        }
    }

    // stratified split: ~10% train, ~20% val, rest test
    let mut train = vec![];
    let mut val = vec![];
    let mut test = vec![];
    for c in 0..classes {
        let mut idx = members[c].clone();
        rng.shuffle(&mut idx);
        let n_tr = ((idx.len() as f64 * 0.10).round() as usize).max(3);
        let n_va = ((idx.len() as f64 * 0.20).round() as usize).max(3);
        for (k, &i) in idx.iter().enumerate() {
            if k < n_tr {
                train.push(i);
            } else if k < n_tr + n_va {
                val.push(i);
            } else {
                test.push(i);
            }
        }
    }
    Dataset { hg, x, labels, classes, split: Split { train, val, test } }
}

// ------------------------------------------------------------ real datasets

/// Divide every feature row by its sum (the standard Planetoid/GCN preprocessing).
pub fn row_normalize(x: &mut Mat) {
    for i in 0..x.r {
        let s: f64 = x.row(i).iter().sum();
        if s > 0.0 {
            for j in 0..x.c {
                x.d[i * x.c + j] /= s;
            }
        }
    }
}

fn read_file(p: &Path) -> Result<String, String> {
    std::fs::read_to_string(p).map_err(|e| format!("cannot read {}: {e}", p.display()))
}

fn read_idx(p: &Path, n: usize) -> Result<Vec<usize>, String> {
    let mut v = vec![];
    for (ln, line) in read_file(p)?.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let i: usize = t.parse().map_err(|_| format!("{}:{}: bad index {t:?}", p.display(), ln + 1))?;
        if i >= n {
            return Err(format!("{}:{}: index {i} out of range for n={n}", p.display(), ln + 1));
        }
        v.push(i);
    }
    Ok(v)
}

/// Load a Planetoid-style citation network in the plain-text layout used by the NBSC study:
///  * `content`: one line per node, whitespace-separated `id  f_1 .. f_F  label`;
///  * `cites`:   one `id id` pair per line (undirected after symmetrisation, deduplicated, self-loops dropped);
///  * `train/val/test`: one 0-based node index per line (the published Planetoid split).
/// The graph becomes a 2-uniform hypergraph (clique expansion = the graph itself).
pub fn load_planetoid(
    content: &Path,
    cites: &Path,
    train: &Path,
    val: &Path,
    test: &Path,
    normalize_rows: bool,
) -> Result<Dataset, String> {
    let mut id_to_idx: HashMap<String, usize> = HashMap::new();
    let mut rows: Vec<Vec<f64>> = vec![];
    let mut label_ids: HashMap<String, usize> = HashMap::new();
    let mut labels = vec![];
    let mut width: Option<usize> = None;
    for (ln, line) in read_file(content)?.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 3 {
            return Err(format!("{}:{}: expected id, features, label", content.display(), ln + 1));
        }
        let feats = &f[1..f.len() - 1];
        match width {
            None => width = Some(feats.len()),
            Some(w) if w != feats.len() => {
                return Err(format!("{}:{}: feature width {} != {w}", content.display(), ln + 1, feats.len()))
            }
            _ => {}
        }
        id_to_idx.insert(f[0].to_string(), rows.len());
        rows.push(feats.iter().map(|s| s.parse::<f64>().unwrap_or(0.0)).collect());
        let next = label_ids.len();
        let li = *label_ids.entry(f[f.len() - 1].to_string()).or_insert(next);
        labels.push(li);
    }
    let n = rows.len();
    let fdim = width.unwrap_or(0);
    let mut x = Mat::zeros(n, fdim);
    for (i, r) in rows.iter().enumerate() {
        x.d[i * fdim..(i + 1) * fdim].copy_from_slice(r);
    }
    if normalize_rows {
        row_normalize(&mut x);
    }
    let mut hg = Hypergraph::new(n);
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    for (ln, line) in read_file(cites)?.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 2 {
            return Err(format!("{}:{}: expected two ids", cites.display(), ln + 1));
        }
        if let (Some(&u), Some(&v)) = (id_to_idx.get(f[0]), id_to_idx.get(f[1])) {
            if u != v && seen.insert((u.min(v), u.max(v))) {
                hg.add_edge(vec![u, v], 1.0);
            }
        }
    }
    let split = Split { train: read_idx(train, n)?, val: read_idx(val, n)?, test: read_idx(test, n)? };
    Ok(Dataset { hg, x, labels, classes: label_ids.len(), split })
}

/// Convenience: `dir/<name>.{content,cites,train.idx,val.idx,test.idx}`, e.g. name = "cora_planetoid".
pub fn load_planetoid_dir(dir: &Path, name: &str, normalize_rows: bool) -> Result<Dataset, String> {
    load_planetoid(
        &dir.join(format!("{name}.content")),
        &dir.join(format!("{name}.cites")),
        &dir.join(format!("{name}.train.idx")),
        &dir.join(format!("{name}.val.idx")),
        &dir.join(format!("{name}.test.idx")),
        normalize_rows,
    )
}
