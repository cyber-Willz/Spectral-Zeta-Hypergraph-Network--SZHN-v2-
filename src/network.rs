//! The Spectral-Zeta Hypergraph Network (SZHN) v0.3.
//!
//! One layer maps H (n x d_in) to
//!
//!   U_h = H W_h                              (project first: cheap when d_in is large)
//!   G_h = sum_{k=1..K} c_k  F_h[k-1] U_h     (filter taps; F_h are *matrix-free* sparse recurrences)
//!   Z   = sum_h G_h  [+ H W_skip] + b
//!   H'  = act( LayerNorm(Z) )                 (LayerNorm optional)
//!
//! Tap weights c_k come either from a **learnable Dirichlet series**
//! c_k = k^{-sigma} cos(t ln k) = Re(k^{-s}), s = sigma + i t, or are **fixed**
//! (e.g. [0, 1] reproduces a GCN layer exactly when F is the renormalised adjacency).
//!
//! Filter families F:
//!  * `Graph`            -- (D^-1/2 A D^-1/2)^j on the weighted clique expansion;
//!  * `GcnNorm`          -- (D~^-1/2 (A+I) D~^-1/2)^j, Kipf-Welling renormalisation;
//!  * `NonBacktracking`  -- normalised non-backtracking walk matrices A_j (Ihara channel),
//!                          **spectral-norm capped** so no tap is expansive.
//!
//! Lessons carried over from the NBSC energy-stabilised-deep-stacks study
//! (see CHANGELOG): (1) non-backtracking taps rescaled by a spectral radius can be
//! *expansive* (||A/rho_B||_2 > 1), so deep stacks blow up -> we measure and cap each
//! tap's operator norm and offer LayerNorm; (2) a loss-side Dirichlet-energy penalty
//! mostly shrank the signal instead of fixing the operator -> it stays optional, default off.

use crate::data::Dataset;
use crate::hypergraph::Hypergraph;
use crate::linalg::Mat;
use crate::rng::Rng;
use crate::sparse::{Csr, RowSparse};
use crate::spectral::Spectrum;
use crate::zeta::{dirichlet_coeff, ZETA_ZERO_IM};

/// Dense eigen-analysis (mu_2, projection readout) is only attempted up to this many nodes.
pub const DENSE_SPECTRAL_LIMIT: usize = 700;
const LN_EPS: f64 = 1e-5;
/// Data layers at least this wide use the row-sparse input path.
pub const SPARSE_INPUT_MIN_WIDTH: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Graph,
    GcnNorm,
    NonBacktracking,
}

impl Family {
    fn idx(self) -> usize {
        match self {
            Family::Graph => 0,
            Family::GcnNorm => 1,
            Family::NonBacktracking => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Tanh,
    Relu,
    Identity,
}

fn act_apply(a: Act, z: &Mat) -> Mat {
    match a {
        Act::Tanh => z.map(f64::tanh),
        Act::Relu => z.map(|v| v.max(0.0)),
        Act::Identity => z.clone(),
    }
}

fn act_backward(a: Act, z: &Mat, out: &Mat, d_out: &Mat) -> Mat {
    let mut d = d_out.clone();
    match a {
        Act::Tanh => {
            for (g, o) in d.d.iter_mut().zip(&out.d) {
                *g *= 1.0 - o * o;
            }
        }
        Act::Relu => {
            for (g, zz) in d.d.iter_mut().zip(&z.d) {
                if *zz <= 0.0 {
                    *g = 0.0;
                }
            }
        }
        Act::Identity => {}
    }
    d
}

fn layer_norm_forward(z: &Mat) -> (Mat, Vec<f64>) {
    let d = z.c as f64;
    let mut out = Mat::zeros(z.r, z.c);
    let mut rstd = vec![0.0; z.r];
    for i in 0..z.r {
        let row = z.row(i);
        let mean = row.iter().sum::<f64>() / d;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d;
        let r = 1.0 / (var + LN_EPS).sqrt();
        rstd[i] = r;
        for j in 0..z.c {
            out.d[i * z.c + j] = (row[j] - mean) * r;
        }
    }
    (out, rstd)
}

fn layer_norm_backward(dzhat: &Mat, zhat: &Mat, rstd: &[f64]) -> Mat {
    let d = zhat.c as f64;
    let mut out = Mat::zeros(zhat.r, zhat.c);
    for i in 0..zhat.r {
        let g = dzhat.row(i);
        let z = zhat.row(i);
        let m1 = g.iter().sum::<f64>() / d;
        let m2 = g.iter().zip(z).map(|(a, b)| a * b).sum::<f64>() / d;
        for j in 0..zhat.c {
            out.d[i * zhat.c + j] = rstd[i] * (g[j] - m1 - z[j] * m2);
        }
    }
    out
}

fn scale_rows(x: &Mat, d: &[f64], shift: f64) -> Mat {
    let mut out = x.clone();
    for i in 0..x.r {
        let f = d[i] + shift;
        for j in 0..x.c {
            out.d[i * x.c + j] *= f;
        }
    }
    out
}

/// Raw non-backtracking walk operators applied to X: [A_0 X, ..., A_{count-1} X] where
/// A_0 = I, A_1 = A, A_2 = A^2 - D, A_{k+1} = A A_k - (D - I) A_{k-1}.
fn nb_raw(adj: &Csr, deg: &[f64], x: &Mat, count: usize) -> Vec<Mat> {
    let mut raw = vec![x.clone()];
    if count > 1 {
        raw.push(adj.spmm(x));
    }
    if count > 2 {
        let a1 = adj.spmm(&raw[1]);
        raw.push(a1.minus(&scale_rows(x, deg, 0.0)));
    }
    let mut j = 2;
    while raw.len() < count {
        let a = adj.spmm(&raw[j]);
        let m = scale_rows(&raw[j - 1], deg, -1.0);
        raw.push(a.minus(&m));
        j += 1;
    }
    raw
}

/// Power-iteration estimate of ||F||_2 for a symmetric operator F given as a closure.
fn estimate_norm(f: impl Fn(&Mat) -> Mat, n: usize, iters: usize, rng: &mut Rng) -> f64 {
    let mut v = Mat::from_fn(n, 1, |_, _| rng.normal());
    let nv = v.frob_norm();
    v = v.scale(1.0 / nv);
    let mut est = 0.0;
    for _ in 0..iters {
        let w = f(&v);
        let nw = w.frob_norm();
        if nw < 1e-300 {
            return 0.0;
        }
        est = nw;
        v = w.scale(1.0 / nw);
    }
    est
}

// ----------------------------------------------------------------- operators

#[derive(Clone, Copy, Debug)]
pub struct OperatorOptions {
    /// Cap every non-backtracking tap at operator norm 1 (non-expansive).
    pub cap_nb: bool,
    /// Optional low-pass projection readout onto the q smoothest Laplacian eigenvectors
    /// (dense; only available when n <= DENSE_SPECTRAL_LIMIT).
    pub proj_dim: Option<usize>,
}

impl Default for OperatorOptions {
    fn default() -> Self {
        OperatorOptions { cap_nb: true, proj_dim: None }
    }
}

/// Matrix-free operator bundle derived from the hypergraph. No dense n x n matrix is
/// formed unless n <= DENSE_SPECTRAL_LIMIT (for the optional spectral certificate).
#[derive(Clone, Debug)]
pub struct Operators {
    pub n: usize,
    pub k: usize,
    a_hat: Csr,
    s_hat: Csr,
    nb_adj: Csr,
    nb_deg: Vec<f64>,
    /// Final scale applied to the raw non-backtracking operator of order j.
    pub nb_scale: Vec<f64>,
    /// Estimated ||tap_j||_2 of the normalised non-backtracking taps *before* capping.
    pub nb_norm_precap: Vec<f64>,
    /// Second-smallest eigenvalue of I - D^-1/2 A D^-1/2 (only when n <= DENSE_SPECTRAL_LIMIT).
    pub mu2: Option<f64>,
    /// Trivial eigenvector (D^{1/2} 1 on a connected graph).
    pub v1: Option<Vec<f64>>,
    pub proj: Option<Mat>,
}

impl Operators {
    pub fn build(hg: &Hypergraph, k: usize, opts: OperatorOptions) -> Self {
        assert!(k >= 1);
        let a = hg.clique_expansion_csr();
        let n = a.n;
        let deg = a.row_sums();
        let inv: Vec<f64> = deg.iter().map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }).collect();
        let a_hat = a.scaled_sym(&inv, &inv);
        let s_deg: Vec<f64> = deg.iter().map(|d| 1.0 / (d + 1.0).sqrt()).collect();
        let s_hat = a.with_identity(1.0).scaled_sym(&s_deg, &s_deg);

        // Non-backtracking channel on the unweighted support.
        let nb_adj = a.map_vals(|v| if v > 0.0 { 1.0 } else { 0.0 });
        let nb_deg = nb_adj.row_sums();
        let dbar = nb_deg.iter().sum::<f64>() / n as f64;
        let s = (dbar - 1.0).max(1e-9);
        let pre: Vec<f64> = (0..k).map(|j| if j == 0 { 1.0 } else { 1.0 / (dbar * s.powi(j as i32 - 1)) }).collect();
        let mut rng = Rng::new(12345);
        let mut norm_pre = vec![1.0; k];
        let mut scale = pre.clone();
        for j in 1..k {
            let est = estimate_norm(|v| nb_raw(&nb_adj, &nb_deg, v, j + 1)[j].scale(pre[j]), n, 200, &mut rng);
            norm_pre[j] = est;
            if opts.cap_nb && est > 1.0 {
                scale[j] = pre[j] / est;
            }
        }

        let (mu2, v1, proj) = if n <= DENSE_SPECTRAL_LIMIT && n >= 2 {
            let lsym = Mat::identity(n).minus(&a_hat.to_dense());
            let spec = Spectrum::of(&lsym);
            let proj = opts.proj_dim.map(|q| {
                let q = q.min(n);
                let u = Mat::from_fn(n, q, |i, j| spec.vectors[(i, j)]);
                u.matmul(&u.t())
            });
            (Some(spec.values[1]), Some(spec.vector(0)), proj)
        } else {
            if opts.proj_dim.is_some() {
                eprintln!("szhn: spectral projection readout needs n <= {DENSE_SPECTRAL_LIMIT}; ignoring proj_dim");
            }
            (None, None, None)
        };
        Operators { n, k, a_hat, s_hat, nb_adj, nb_deg, nb_scale: scale, nb_norm_precap: norm_pre, mu2, v1, proj }
    }

    /// [F_0 X, F_1 X, ..., F_{K-1} X] for the chosen family (matrix-free).
    pub fn propagate(&self, fam: Family, x: &Mat) -> Vec<Mat> {
        let k = self.k;
        match fam {
            Family::Graph | Family::GcnNorm => {
                let op = if fam == Family::Graph { &self.a_hat } else { &self.s_hat };
                let mut out = vec![x.clone()];
                for j in 1..k {
                    let next = op.spmm(&out[j - 1]);
                    out.push(next);
                }
                out
            }
            Family::NonBacktracking => {
                let raw = nb_raw(&self.nb_adj, &self.nb_deg, x, k);
                raw.into_iter().enumerate().map(|(j, m)| if j == 0 { m } else { m.scale(self.nb_scale[j]) }).collect()
            }
        }
    }

    /// (I - D^-1/2 A D^-1/2) X.
    pub fn lsym_apply(&self, x: &Mat) -> Mat {
        x.minus(&self.a_hat.spmm(x))
    }
}

// -------------------------------------------------------------------- layers

#[derive(Clone, Debug)]
pub enum Taps {
    /// Learnable (or frozen) Dirichlet series c_k = k^-sigma cos(t ln k).
    Zeta { sigma: f64, t: f64, learnable: bool },
    /// Fixed tap weights (padded with zeros).
    Fixed(Vec<f64>),
}

#[derive(Clone, Debug)]
pub struct Head {
    pub family: Family,
    pub taps: Taps,
    pub w: Mat,
}

impl Head {
    /// (c_k, dc_k/dsigma, dc_k/dt) for k = 1..=K.
    fn coeffs(&self, k: usize) -> Vec<(f64, f64, f64)> {
        (0..k)
            .map(|i| match &self.taps {
                Taps::Zeta { sigma, t, .. } => dirichlet_coeff(i + 1, *sigma, *t),
                Taps::Fixed(v) => (v.get(i).copied().unwrap_or(0.0), 0.0, 0.0),
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub heads: Vec<Head>,
    pub w_skip: Option<Mat>,
    pub b: Vec<f64>,
    pub act: Act,
    pub layer_norm: bool,
    pub dropout: f64,
}

#[derive(Clone, Debug)]
pub struct HeadGrad {
    pub zeta: bool,
    pub dsigma: f64,
    pub dt: f64,
    pub dw: Mat,
}

#[derive(Clone, Debug)]
pub struct LayerGrad {
    pub heads: Vec<HeadGrad>,
    pub dw_skip: Option<Mat>,
    pub db: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Cache {
    /// Layer input after dropout (empty when the sparse input path is used).
    pub h: Mat,
    /// Row-sparse layer input after dropout (data layer with wide, sparse features).
    pub h_sp: Option<RowSparse>,
    pub mask: Option<Mat>,
    /// fu[head][k] = F_k (H W_head)
    pub fu: Vec<Vec<Mat>>,
    pub zhat: Mat,
    pub rstd: Vec<f64>,
    pub h_out: Mat,
}

impl Layer {
    fn forward(&self, ops: &Operators, h_in: &Mat, drop_seed: Option<u64>, is_input: bool) -> Cache {
        let n = h_in.r;
        let dout = self.b.len();
        if is_input && h_in.c >= SPARSE_INPUT_MIN_WIDTH {
            // Wide sparse data layer: touch only stored entries (no input gradient is ever needed here).
            let mut hs = RowSparse::from_dense(h_in);
            if let (Some(seed), true) = (drop_seed, self.dropout > 0.0) {
                hs.dropout(self.dropout, &mut Rng::new(seed));
            }
            let mut z = match &self.w_skip {
                Some(ws) => hs.matmul(ws),
                None => Mat::zeros(n, dout),
            };
            let mut fu_all = Vec::with_capacity(self.heads.len());
            for head in &self.heads {
                let u = hs.matmul(&head.w);
                let fu = ops.propagate(head.family, &u);
                for (k, (c, _, _)) in head.coeffs(ops.k).into_iter().enumerate() {
                    if c != 0.0 {
                        z.axpy(c, &fu[k]);
                    }
                }
                fu_all.push(fu);
            }
            for i in 0..n {
                for j in 0..dout {
                    z.d[i * dout + j] += self.b[j];
                }
            }
            let (zhat, rstd) = if self.layer_norm { layer_norm_forward(&z) } else { (z, vec![]) };
            let h_out = act_apply(self.act, &zhat);
            return Cache { h: Mat::zeros(0, 0), h_sp: Some(hs), mask: None, fu: fu_all, zhat, rstd, h_out };
        }
        let (h, mask) = match drop_seed {
            Some(seed) if self.dropout > 0.0 => {
                let mut rng = Rng::new(seed);
                let keep = 1.0 - self.dropout;
                let m = Mat::from_fn(n, h_in.c, |_, _| if rng.uniform() < keep { 1.0 / keep } else { 0.0 });
                let mut h = h_in.clone();
                for (a, b) in h.d.iter_mut().zip(&m.d) {
                    *a *= b;
                }
                (h, Some(m))
            }
            _ => (h_in.clone(), None),
        };
        let mut z = match &self.w_skip {
            Some(ws) => h.matmul(ws),
            None => Mat::zeros(n, dout),
        };
        let mut fu_all = Vec::with_capacity(self.heads.len());
        for head in &self.heads {
            let u = h.matmul(&head.w);
            let fu = ops.propagate(head.family, &u);
            for (k, (c, _, _)) in head.coeffs(ops.k).into_iter().enumerate() {
                if c != 0.0 {
                    z.axpy(c, &fu[k]);
                }
            }
            fu_all.push(fu);
        }
        for i in 0..n {
            for j in 0..dout {
                z.d[i * dout + j] += self.b[j];
            }
        }
        let (zhat, rstd) = if self.layer_norm { layer_norm_forward(&z) } else { (z, vec![]) };
        let h_out = act_apply(self.act, &zhat);
        Cache { h, h_sp: None, mask, fu: fu_all, zhat, rstd, h_out }
    }

    /// (parameter gradients, gradient w.r.t. the layer input if requested).
    fn backward(&self, ops: &Operators, cache: &Cache, d_out: &Mat, need_dh: bool) -> (LayerGrad, Option<Mat>) {
        let dzhat = act_backward(self.act, &cache.zhat, &cache.h_out, d_out);
        let dz = if self.layer_norm { layer_norm_backward(&dzhat, &cache.zhat, &cache.rstd) } else { dzhat };
        let db = dz.col_sums();
        assert!(!(need_dh && cache.h_sp.is_some()), "sparse input layer cannot propagate input gradients");
        let ht = |m: &Mat| -> Mat {
            match &cache.h_sp {
                Some(sp) => sp.t_matmul(m),
                None => cache.h.t_matmul(m),
            }
        };
        let mut dh = if need_dh { Some(Mat::zeros(cache.h.r, cache.h.c)) } else { None };
        let mut q_cache: [Option<Vec<Mat>>; 3] = [None, None, None];
        let mut hgrads = Vec::with_capacity(self.heads.len());
        for (hi, head) in self.heads.iter().enumerate() {
            let fi = head.family.idx();
            if q_cache[fi].is_none() {
                q_cache[fi] = Some(ops.propagate(head.family, &dz));
            }
            let q = q_cache[fi].as_ref().unwrap();
            let co = head.coeffs(ops.k);
            let mut s = Mat::zeros(dz.r, dz.c);
            let (mut dsigma, mut dt) = (0.0, 0.0);
            let learnable_zeta = matches!(head.taps, Taps::Zeta { learnable: true, .. });
            for (k, &(c, dcs, dct)) in co.iter().enumerate() {
                if c != 0.0 {
                    s.axpy(c, &q[k]);
                }
                if learnable_zeta {
                    let dc = dz.frob_dot(&cache.fu[hi][k]);
                    dsigma += dc * dcs;
                    dt += dc * dct;
                }
            }
            let dw = ht(&s);
            if let Some(dh) = dh.as_mut() {
                dh.add_assign(&s.matmul_t(&head.w));
            }
            hgrads.push(HeadGrad { zeta: matches!(head.taps, Taps::Zeta { .. }), dsigma, dt, dw });
        }
        let dw_skip = self.w_skip.as_ref().map(|ws| {
            if let Some(dh) = dh.as_mut() {
                dh.add_assign(&dz.matmul_t(ws));
            }
            ht(&dz)
        });
        if let (Some(dh), Some(m)) = (dh.as_mut(), cache.mask.as_ref()) {
            for (a, b) in dh.d.iter_mut().zip(&m.d) {
                *a *= b;
            }
        }
        (LayerGrad { heads: hgrads, dw_skip, db }, dh)
    }

    fn n_params(&self) -> usize {
        self.heads
            .iter()
            .map(|h| h.w.d.len() + if matches!(h.taps, Taps::Zeta { .. }) { 2 } else { 0 })
            .sum::<usize>()
            + self.w_skip.as_ref().map_or(0, |w| w.d.len())
            + self.b.len()
    }

    fn push_params(&self, out: &mut Vec<f64>) {
        for h in &self.heads {
            if let Taps::Zeta { sigma, t, .. } = &h.taps {
                out.push(*sigma);
                out.push(*t);
            }
            out.extend_from_slice(&h.w.d);
        }
        if let Some(ws) = &self.w_skip {
            out.extend_from_slice(&ws.d);
        }
        out.extend_from_slice(&self.b);
    }

    fn push_mask(&self, out: &mut Vec<bool>) {
        for h in &self.heads {
            if matches!(h.taps, Taps::Zeta { .. }) {
                out.push(false);
                out.push(false);
            }
            out.extend(std::iter::repeat(true).take(h.w.d.len()));
        }
        if let Some(ws) = &self.w_skip {
            out.extend(std::iter::repeat(true).take(ws.d.len()));
        }
        out.extend(std::iter::repeat(false).take(self.b.len()));
    }

    fn load_params(&mut self, p: &[f64], pos: &mut usize) {
        for h in self.heads.iter_mut() {
            if let Taps::Zeta { sigma, t, .. } = &mut h.taps {
                *sigma = p[*pos];
                *t = p[*pos + 1];
                *pos += 2;
            }
            let len = h.w.d.len();
            h.w.d.copy_from_slice(&p[*pos..*pos + len]);
            *pos += len;
        }
        if let Some(ws) = self.w_skip.as_mut() {
            let len = ws.d.len();
            ws.d.copy_from_slice(&p[*pos..*pos + len]);
            *pos += len;
        }
        let len = self.b.len();
        self.b.copy_from_slice(&p[*pos..*pos + len]);
        *pos += len;
    }
}

impl LayerGrad {
    fn push(&self, out: &mut Vec<f64>) {
        for h in &self.heads {
            if h.zeta {
                out.push(h.dsigma);
                out.push(h.dt);
            }
            out.extend_from_slice(&h.dw.d);
        }
        if let Some(d) = &self.dw_skip {
            out.extend_from_slice(&d.d);
        }
        out.extend_from_slice(&self.db);
    }
}

// ------------------------------------------------------------------- network

#[derive(Clone, Debug)]
pub enum TapSpec {
    /// Dirichlet series initialised at sigma = 1/2, imaginary part `t0`.
    Zeta { t0: f64, learnable: bool },
    Fixed(Vec<f64>),
}

#[derive(Clone, Debug)]
pub struct HeadSpec {
    pub family: Family,
    pub taps: TapSpec,
}

#[derive(Clone, Debug)]
pub struct NetConfig {
    pub in_dim: usize,
    pub hidden: Vec<usize>,
    pub classes: usize,
    /// Number of taps K (operator orders 0..K-1).
    pub k_terms: usize,
    pub heads: Vec<HeadSpec>,
    /// Include the identity (skip) branch H W_skip.
    pub skip: bool,
    pub layer_norm: bool,
    /// Dropout on every layer's input (training only).
    pub dropout: f64,
    /// Cap non-backtracking taps at operator norm 1.
    pub cap_operators: bool,
    /// Optional spectral-projection readout (n <= DENSE_SPECTRAL_LIMIT).
    pub proj_dim: Option<usize>,
    pub seed: u64,
}

impl NetConfig {
    fn base(in_dim: usize, hidden: Vec<usize>, classes: usize) -> Self {
        NetConfig {
            in_dim,
            hidden,
            classes,
            k_terms: 3,
            heads: vec![],
            skip: true,
            layer_norm: false,
            dropout: 0.0,
            cap_operators: true,
            proj_dim: None,
            seed: 0,
        }
    }

    fn zeta_heads(families: &[Family], per_family: usize, learnable: bool) -> Vec<HeadSpec> {
        let mut v = vec![];
        for &f in families {
            for j in 0..per_family {
                // head 0: critical line, t = 0 (low-pass); further heads start at the first zeta zeros
                let t0 = if j == 0 { 0.0 } else { ZETA_ZERO_IM[(j - 1) % ZETA_ZERO_IM.len()] };
                v.push(HeadSpec { family: f, taps: TapSpec::Zeta { t0, learnable } });
            }
        }
        v
    }

    /// Plain MLP (no graph).
    pub fn mlp(in_dim: usize, hidden: Vec<usize>, classes: usize) -> Self {
        Self::base(in_dim, hidden, classes)
    }

    /// Kipf-Welling GCN: H' = act(S H W), S = D~^-1/2 (A+I) D~^-1/2, no skip branch.
    pub fn gcn(in_dim: usize, hidden: Vec<usize>, classes: usize) -> Self {
        let mut c = Self::base(in_dim, hidden, classes);
        c.k_terms = 2;
        c.skip = false;
        c.heads = vec![HeadSpec { family: Family::GcnNorm, taps: TapSpec::Fixed(vec![0.0, 1.0]) }];
        c
    }

    /// Full SZHN: graph + non-backtracking channels, learnable zeta taps.
    pub fn szhn(in_dim: usize, hidden: Vec<usize>, classes: usize, k_terms: usize, heads_per_family: usize) -> Self {
        let mut c = Self::base(in_dim, hidden, classes);
        c.k_terms = k_terms;
        c.layer_norm = true;
        c.heads = Self::zeta_heads(&[Family::Graph, Family::NonBacktracking], heads_per_family, true);
        c
    }

    /// Ablation: graph channel only (no non-backtracking), learnable zeta taps.
    pub fn szhn_graph_only(in_dim: usize, hidden: Vec<usize>, classes: usize, k_terms: usize, heads: usize) -> Self {
        let mut c = Self::base(in_dim, hidden, classes);
        c.k_terms = k_terms;
        c.layer_norm = true;
        c.heads = Self::zeta_heads(&[Family::Graph], heads, true);
        c
    }

    /// Ablation: zeta taps frozen at their initial values.
    pub fn with_frozen_zeta(mut self) -> Self {
        for h in self.heads.iter_mut() {
            if let TapSpec::Zeta { learnable, .. } = &mut h.taps {
                *learnable = false;
            }
        }
        self
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Regularizers {
    /// Penalise hidden layers whose Rayleigh quotient falls below `energy_tau`.
    /// NBSC's study found loss-side energy penalties mostly shrink the signal: default off.
    pub energy_tau: f64,
    pub energy_lambda: f64,
    /// lambda * sum_h (sigma_h - 1/2)^2 over learnable zeta heads.
    pub zeta_anchor: f64,
}

#[derive(Clone, Debug)]
pub struct Szhn {
    pub cfg: NetConfig,
    pub ops: Operators,
    pub layers: Vec<Layer>,
    pub reg: Regularizers,
}

pub struct Forward {
    pub caches: Vec<Cache>,
    pub logits: Mat,
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub epochs: usize,
    pub lr: f64,
    pub weight_decay: f64,
}

#[derive(Clone, Debug)]
pub struct TrainReport {
    pub best_epoch: usize,
    pub val_acc: f64,
    pub test_acc: f64,
    pub train_acc: f64,
    pub loss_history: Vec<f64>,
}

fn glorot(r: usize, c: usize, scale: f64, rng: &mut Rng) -> Mat {
    let lim = (6.0 / (r + c) as f64).sqrt() * scale;
    Mat::from_fn(r, c, |_, _| (2.0 * rng.uniform() - 1.0) * lim)
}

/// Rayleigh quotient tr(H^T L H)/tr(H^T H) and its gradient w.r.t. H.
fn rayleigh_and_grad(ops: &Operators, h: &Mat) -> (f64, Mat) {
    let lh = ops.lsym_apply(h);
    let num = h.frob_dot(&lh);
    let den = h.frob_dot(h) + 1e-12;
    let r = num / den;
    let grad = lh.minus(&h.scale(r)).scale(2.0 / den);
    (r, grad)
}

fn softmax_ce_row(row: &[f64]) -> Vec<f64> {
    let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<f64> = row.iter().map(|v| (v - mx).exp()).collect();
    let z: f64 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= z;
    }
    p
}

impl Szhn {
    /// Build operators from the hypergraph and initialise parameters.
    pub fn build(cfg: NetConfig, hg: &Hypergraph) -> Self {
        let ops = Operators::build(hg, cfg.k_terms, OperatorOptions { cap_nb: cfg.cap_operators, proj_dim: cfg.proj_dim });
        Self::new(cfg, ops)
    }

    pub fn new(cfg: NetConfig, ops: Operators) -> Self {
        let mut rng = Rng::new(cfg.seed);
        let mut dims = vec![cfg.in_dim];
        dims.extend(&cfg.hidden);
        dims.push(cfg.classes);
        let nl = dims.len() - 1;
        let branches = cfg.heads.len() + usize::from(cfg.skip);
        assert!(branches > 0, "a layer needs at least one head or the skip branch");
        let share = 1.0 / (branches as f64).sqrt();
        let mut layers = vec![];
        for l in 0..nl {
            let (din, dout) = (dims[l], dims[l + 1]);
            let heads = cfg
                .heads
                .iter()
                .map(|spec| Head {
                    family: spec.family,
                    taps: match &spec.taps {
                        TapSpec::Zeta { t0, learnable } => Taps::Zeta { sigma: 0.5, t: *t0, learnable: *learnable },
                        TapSpec::Fixed(v) => Taps::Fixed(v.clone()),
                    },
                    w: glorot(din, dout, share, &mut rng),
                })
                .collect();
            let last = l + 1 == nl;
            layers.push(Layer {
                heads,
                w_skip: if cfg.skip { Some(glorot(din, dout, share, &mut rng)) } else { None },
                b: vec![0.0; dout],
                act: if last { Act::Identity } else if cfg.heads.is_empty() { Act::Relu } else { Act::Tanh },
                layer_norm: cfg.layer_norm && !last,
                dropout: cfg.dropout,
            });
        }
        Szhn { cfg, ops, layers, reg: Regularizers::default() }
    }

    fn layer_seed(seed: u64, l: usize) -> u64 {
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(l as u64 * 0x1000_0000_01B3)
    }

    /// `drop_seed = Some(s)` enables dropout (training); `None` is evaluation mode.
    pub fn forward(&self, x: &Mat, drop_seed: Option<u64>) -> Forward {
        let mut caches: Vec<Cache> = Vec::with_capacity(self.layers.len());
        let mut h = x.clone();
        for (l, layer) in self.layers.iter().enumerate() {
            let c = layer.forward(&self.ops, &h, drop_seed.map(|s| Self::layer_seed(s, l)), l == 0);
            h = c.h_out.clone();
            caches.push(c);
        }
        let logits = match &self.ops.proj {
            Some(q) => q.matmul(&h),
            None => h,
        };
        Forward { caches, logits }
    }

    pub fn predict(&self, x: &Mat) -> Vec<usize> {
        let f = self.forward(x, None);
        (0..f.logits.r)
            .map(|i| {
                let row = f.logits.row(i);
                let mut best = 0;
                for k in 1..row.len() {
                    if row[k] > row[best] {
                        best = k;
                    }
                }
                best
            })
            .collect()
    }

    pub fn accuracy(pred: &[usize], labels: &[usize], idx: &[usize]) -> f64 {
        if idx.is_empty() {
            return 0.0;
        }
        idx.iter().filter(|&&i| pred[i] == labels[i]).count() as f64 / idx.len() as f64
    }

    /// (accuracy, mean cross-entropy) over `idx` from one evaluation-mode forward pass.
    pub fn eval_metrics(&self, x: &Mat, labels: &[usize], idx: &[usize]) -> (f64, f64) {
        let f = self.forward(x, None);
        let (mut correct, mut loss) = (0usize, 0.0);
        for &i in idx {
            let row = f.logits.row(i);
            let p = softmax_ce_row(row);
            loss -= p[labels[i]].max(1e-300).ln();
            let mut best = 0;
            for k in 1..row.len() {
                if row[k] > row[best] {
                    best = k;
                }
            }
            if best == labels[i] {
                correct += 1;
            }
        }
        let m = idx.len().max(1) as f64;
        (correct as f64 / m, loss / m)
    }

    /// Mean cross-entropy over `idx` in evaluation mode.
    pub fn eval_loss(&self, x: &Mat, labels: &[usize], idx: &[usize]) -> f64 {
        let f = self.forward(x, None);
        let mut loss = 0.0;
        for &i in idx {
            let p = softmax_ce_row(f.logits.row(i));
            loss -= p[labels[i]].max(1e-300).ln();
        }
        loss / idx.len().max(1) as f64
    }

    /// Cross-entropy on `train` plus regularisers; returns (loss, per-layer gradients).
    pub fn loss_and_grads(&self, x: &Mat, labels: &[usize], train: &[usize], drop_seed: Option<u64>) -> (f64, Vec<LayerGrad>) {
        let fwd = self.forward(x, drop_seed);
        let n = x.r;
        let c = self.cfg.classes;
        let nt = train.len() as f64;
        let mut dlogits = Mat::zeros(n, c);
        let mut loss = 0.0;
        for &i in train {
            let p = softmax_ce_row(fwd.logits.row(i));
            loss -= p[labels[i]].max(1e-300).ln();
            for k in 0..c {
                dlogits[(i, k)] = (p[k] - if k == labels[i] { 1.0 } else { 0.0 }) / nt;
            }
        }
        loss /= nt;
        let mut d = match &self.ops.proj {
            Some(q) => q.matmul(&dlogits),
            None => dlogits,
        };
        let nl = self.layers.len();
        let mut grads: Vec<Option<LayerGrad>> = vec![None; nl];
        for l in (0..nl).rev() {
            if l + 1 < nl && self.reg.energy_lambda > 0.0 {
                let (r, gr) = rayleigh_and_grad(&self.ops, &fwd.caches[l].h_out);
                let slack = (self.reg.energy_tau - r).max(0.0);
                loss += self.reg.energy_lambda * slack * slack;
                d.axpy(-2.0 * self.reg.energy_lambda * slack, &gr);
            }
            let (g, dh) = self.layers[l].backward(&self.ops, &fwd.caches[l], &d, l > 0);
            grads[l] = Some(g);
            if let Some(dh) = dh {
                d = dh;
            }
        }
        let mut grads: Vec<LayerGrad> = grads.into_iter().map(|g| g.unwrap()).collect();
        if self.reg.zeta_anchor > 0.0 {
            for (l, layer) in self.layers.iter().enumerate() {
                for (h, head) in layer.heads.iter().enumerate() {
                    if let Taps::Zeta { sigma, learnable: true, .. } = &head.taps {
                        let dev = sigma - 0.5;
                        loss += self.reg.zeta_anchor * dev * dev;
                        grads[l].heads[h].dsigma += 2.0 * self.reg.zeta_anchor * dev;
                    }
                }
            }
        }
        (loss, grads)
    }

    // ---- flat parameter access (Adam, gradient checks)
    pub fn num_params(&self) -> usize {
        self.layers.iter().map(|l| l.n_params()).sum()
    }

    pub fn get_params(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(self.num_params());
        for l in &self.layers {
            l.push_params(&mut v);
        }
        v
    }

    pub fn set_params(&mut self, p: &[f64]) {
        assert_eq!(p.len(), self.num_params());
        let mut pos = 0;
        for l in self.layers.iter_mut() {
            l.load_params(p, &mut pos);
        }
    }

    pub fn flatten_grads(&self, grads: &[LayerGrad]) -> Vec<f64> {
        let mut v = Vec::with_capacity(self.num_params());
        for g in grads {
            g.push(&mut v);
        }
        v
    }

    fn decay_mask(&self) -> Vec<bool> {
        let mut m = Vec::with_capacity(self.num_params());
        for l in &self.layers {
            l.push_mask(&mut m);
        }
        m
    }

    /// Zero out the gradient entries of frozen zeta taps.
    fn freeze_mask(&self) -> Vec<bool> {
        let mut m = vec![];
        for l in &self.layers {
            for h in &l.heads {
                if let Taps::Zeta { learnable, .. } = &h.taps {
                    m.push(*learnable);
                    m.push(*learnable);
                }
                m.extend(std::iter::repeat(true).take(h.w.d.len()));
            }
            if let Some(ws) = &l.w_skip {
                m.extend(std::iter::repeat(true).take(ws.d.len()));
            }
            m.extend(std::iter::repeat(true).take(l.b.len()));
        }
        m
    }

    fn clamp(&mut self) {
        for l in self.layers.iter_mut() {
            for h in l.heads.iter_mut() {
                if let Taps::Zeta { sigma, t, .. } = &mut h.taps {
                    *sigma = sigma.clamp(-1.0, 3.0);
                    *t = t.clamp(-60.0, 60.0);
                }
            }
        }
    }

    /// Adam with L2 weight decay on weight matrices; model selection on validation accuracy
    /// (ties broken by lower validation loss).
    pub fn train(&mut self, data: &Dataset, tc: &TrainConfig) -> TrainReport {
        let mut params = self.get_params();
        let np = params.len();
        let (mut m, mut v) = (vec![0.0; np], vec![0.0; np]);
        let decay = self.decay_mask();
        let live = self.freeze_mask();
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let mut best = (-1.0f64, f64::INFINITY);
        let mut best_params = params.clone();
        let mut best_epoch = 0;
        let mut history = Vec::with_capacity(tc.epochs);
        for epoch in 1..=tc.epochs {
            let seed = self.cfg.seed.wrapping_mul(1_000_003).wrapping_add(epoch as u64);
            let (loss, grads) = self.loss_and_grads(&data.x, &data.labels, &data.split.train, Some(seed));
            let g = self.flatten_grads(&grads);
            for i in 0..np {
                if !live[i] {
                    continue;
                }
                let mut gi = g[i];
                if decay[i] {
                    gi += tc.weight_decay * params[i];
                }
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / (1.0 - b1.powi(epoch as i32));
                let vh = v[i] / (1.0 - b2.powi(epoch as i32));
                params[i] -= tc.lr * mh / (vh.sqrt() + eps);
            }
            self.set_params(&params);
            self.clamp();
            params = self.get_params();
            let (va, vl) = self.eval_metrics(&data.x, &data.labels, &data.split.val);
            if va > best.0 || (va == best.0 && vl < best.1) {
                best = (va, vl);
                best_params = params.clone();
                best_epoch = epoch;
            }
            history.push(loss);
        }
        self.set_params(&best_params);
        let pred = self.predict(&data.x);
        TrainReport {
            best_epoch,
            val_acc: Self::accuracy(&pred, &data.labels, &data.split.val),
            test_acc: Self::accuracy(&pred, &data.labels, &data.split.test),
            train_acc: Self::accuracy(&pred, &data.labels, &data.split.train),
            loss_history: history,
        }
    }

    // ---- spectral diagnostics (sections 2-3)

    /// Per hidden layer: (Rayleigh quotient R(H), Option<R of H projected off the trivial
    /// eigenvector>). When available the second is >= mu_2 (variational characterisation).
    pub fn energy_diagnostics(&self, x: &Mat) -> Vec<(f64, Option<f64>)> {
        let fwd = self.forward(x, None);
        let nl = self.layers.len();
        let mut out = vec![];
        for l in 0..nl.saturating_sub(1) {
            let h = &fwd.caches[l].h_out;
            let (r, _) = rayleigh_and_grad(&self.ops, h);
            let rp = self.ops.v1.as_ref().map(|v1| {
                let mut hp = h.clone();
                for j in 0..h.c {
                    let proj: f64 = (0..h.r).map(|i| v1[i] * h[(i, j)]).sum();
                    for i in 0..h.r {
                        hp[(i, j)] -= proj * v1[i];
                    }
                }
                rayleigh_and_grad(&self.ops, &hp).0
            });
            out.push((r, rp));
        }
        out
    }

    /// Learned (family, sigma, t) for every zeta head of every layer.
    pub fn zeta_parameters(&self) -> Vec<Vec<(Family, f64, f64)>> {
        self.layers
            .iter()
            .map(|l| {
                l.heads
                    .iter()
                    .filter_map(|h| match &h.taps {
                        Taps::Zeta { sigma, t, .. } => Some((h.family, *sigma, *t)),
                        _ => None,
                    })
                    .collect()
            })
            .collect()
    }
}
