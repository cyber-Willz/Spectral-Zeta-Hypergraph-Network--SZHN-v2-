//! Compressed-sparse-row matrices: the backbone of SZHN's matrix-free operators.
//!
//! The dense n x n operators of v0.1/v0.2 cannot scale past a few hundred
//! nodes (a single 19,717 x 19,717 f64 matrix is ~3 GB). Everything the
//! network needs is a *recurrence* of sparse products, so no dense operator
//! is ever formed.

use crate::linalg::Mat;

#[derive(Clone, Debug)]
pub struct Csr {
    pub n: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub vals: Vec<f64>,
}

impl Csr {
    /// Build from (row, col, value) triplets; duplicates are summed.
    pub fn from_triplets(n: usize, mut t: Vec<(usize, usize, f64)>) -> Csr {
        t.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let mut indptr = vec![0usize; n + 1];
        let mut indices = Vec::with_capacity(t.len());
        let mut vals: Vec<f64> = Vec::with_capacity(t.len());
        let mut last: Option<(usize, usize)> = None;
        for (i, j, v) in t {
            assert!(i < n && j < n);
            if last == Some((i, j)) {
                *vals.last_mut().unwrap() += v;
            } else {
                indices.push(j);
                vals.push(v);
                indptr[i + 1] += 1;
                last = Some((i, j));
            }
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        Csr { n, indptr, indices, vals }
    }

    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Y = self * X  (X is n x c).
    pub fn spmm(&self, x: &Mat) -> Mat {
        assert_eq!(x.r, self.n, "spmm shape mismatch");
        let c = x.c;
        let mut out = Mat::zeros(self.n, c);
        for i in 0..self.n {
            let o = i * c;
            for p in self.indptr[i]..self.indptr[i + 1] {
                let j = self.indices[p];
                let v = self.vals[p];
                let xr = &x.d[j * c..(j + 1) * c];
                for k in 0..c {
                    out.d[o + k] += v * xr[k];
                }
            }
        }
        out
    }

    pub fn row_sums(&self) -> Vec<f64> {
        (0..self.n).map(|i| self.vals[self.indptr[i]..self.indptr[i + 1]].iter().sum()).collect()
    }

    /// Entry (i, j) scaled by l[i] * r[j].
    pub fn scaled_sym(&self, l: &[f64], r: &[f64]) -> Csr {
        let mut out = self.clone();
        for i in 0..self.n {
            for p in self.indptr[i]..self.indptr[i + 1] {
                out.vals[p] = self.vals[p] * l[i] * r[self.indices[p]];
            }
        }
        out
    }

    pub fn map_vals(&self, f: impl Fn(f64) -> f64) -> Csr {
        Csr { n: self.n, indptr: self.indptr.clone(), indices: self.indices.clone(), vals: self.vals.iter().map(|&v| f(v)).collect() }
    }

    /// self + w * I.
    pub fn with_identity(&self, w: f64) -> Csr {
        let mut t = Vec::with_capacity(self.nnz() + self.n);
        for i in 0..self.n {
            for p in self.indptr[i]..self.indptr[i + 1] {
                t.push((i, self.indices[p], self.vals[p]));
            }
            t.push((i, i, w));
        }
        Csr::from_triplets(self.n, t)
    }

    pub fn to_dense(&self) -> Mat {
        let mut m = Mat::zeros(self.n, self.n);
        for i in 0..self.n {
            for p in self.indptr[i]..self.indptr[i + 1] {
                m[(i, self.indices[p])] += self.vals[p];
            }
        }
        m
    }

    pub fn from_dense(m: &Mat) -> Csr {
        let mut t = vec![];
        for i in 0..m.r {
            for j in 0..m.c {
                if m[(i, j)] != 0.0 {
                    t.push((i, j, m[(i, j)]));
                }
            }
        }
        Csr::from_triplets(m.r, t)
    }
}


/// Rectangular row-sparse matrix used for the (very sparse, very wide) input feature matrix.
/// Products cost O(nnz * d) instead of O(rows * cols * d), and dropout only touches stored entries.
#[derive(Clone, Debug)]
pub struct RowSparse {
    pub r: usize,
    pub c: usize,
    pub indptr: Vec<usize>,
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
}

impl RowSparse {
    pub fn from_dense(m: &Mat) -> RowSparse {
        let mut indptr = vec![0usize; m.r + 1];
        let mut cols = vec![];
        let mut vals = vec![];
        for i in 0..m.r {
            for j in 0..m.c {
                let v = m.d[i * m.c + j];
                if v != 0.0 {
                    cols.push(j);
                    vals.push(v);
                }
            }
            indptr[i + 1] = cols.len();
        }
        RowSparse { r: m.r, c: m.c, indptr, cols, vals }
    }

    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// self * W  (W is c x d).
    pub fn matmul(&self, w: &Mat) -> Mat {
        assert_eq!(self.c, w.r);
        let d = w.c;
        let mut out = Mat::zeros(self.r, d);
        for i in 0..self.r {
            for p in self.indptr[i]..self.indptr[i + 1] {
                let v = self.vals[p];
                let wr = &w.d[self.cols[p] * d..(self.cols[p] + 1) * d];
                let o = &mut out.d[i * d..(i + 1) * d];
                for k in 0..d {
                    o[k] += v * wr[k];
                }
            }
        }
        out
    }

    /// self^T * S  (S is r x d) -> c x d.
    pub fn t_matmul(&self, s: &Mat) -> Mat {
        assert_eq!(self.r, s.r);
        let d = s.c;
        let mut out = Mat::zeros(self.c, d);
        for i in 0..self.r {
            let sr = &s.d[i * d..(i + 1) * d];
            for p in self.indptr[i]..self.indptr[i + 1] {
                let v = self.vals[p];
                let o = &mut out.d[self.cols[p] * d..(self.cols[p] + 1) * d];
                for k in 0..d {
                    o[k] += v * sr[k];
                }
            }
        }
        out
    }

    /// Inverted dropout on the stored entries only (zeros stay zero).
    pub fn dropout(&mut self, p: f64, rng: &mut crate::rng::Rng) {
        let keep = 1.0 - p;
        for v in self.vals.iter_mut() {
            *v = if rng.uniform() < keep { *v / keep } else { 0.0 };
        }
    }
}
