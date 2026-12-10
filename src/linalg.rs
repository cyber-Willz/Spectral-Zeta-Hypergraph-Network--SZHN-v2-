//! Minimal dense linear algebra: real matrices, a cyclic-Jacobi symmetric
//! eigensolver, and complex numbers with a complex determinant.

use std::ops::{Add, Div, Index, IndexMut, Mul, Neg, Sub};

// ---------------------------------------------------------------- real matrix

#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub d: Vec<f64>,
}

impl Index<(usize, usize)> for Mat {
    type Output = f64;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.d[i * self.c + j]
    }
}

impl IndexMut<(usize, usize)> for Mat {
    #[inline]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.d[i * self.c + j]
    }
}

impl Mat {
    pub fn zeros(r: usize, c: usize) -> Self {
        Mat { r, c, d: vec![0.0; r * c] }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = 1.0;
        }
        m
    }

    pub fn from_fn(r: usize, c: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut m = Mat::zeros(r, c);
        for i in 0..r {
            for j in 0..c {
                m.d[i * c + j] = f(i, j);
            }
        }
        m
    }

    pub fn from_vec(r: usize, c: usize, d: Vec<f64>) -> Self {
        assert_eq!(d.len(), r * c);
        Mat { r, c, d }
    }

    pub fn diag(v: &[f64]) -> Self {
        let n = v.len();
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = v[i];
        }
        m
    }

    pub fn row(&self, i: usize) -> &[f64] {
        &self.d[i * self.c..(i + 1) * self.c]
    }

    pub fn col(&self, j: usize) -> Vec<f64> {
        (0..self.r).map(|i| self.d[i * self.c + j]).collect()
    }

    pub fn t(&self) -> Mat {
        Mat::from_fn(self.c, self.r, |i, j| self.d[j * self.c + i])
    }

    pub fn matmul(&self, o: &Mat) -> Mat {
        assert_eq!(self.c, o.r, "matmul shape mismatch");
        let mut out = Mat::zeros(self.r, o.c);
        for i in 0..self.r {
            for k in 0..self.c {
                let a = self.d[i * self.c + k];
                if a == 0.0 {
                    continue;
                }
                let orow = &o.d[k * o.c..(k + 1) * o.c];
                let drow = &mut out.d[i * o.c..(i + 1) * o.c];
                for j in 0..o.c {
                    drow[j] += a * orow[j];
                }
            }
        }
        out
    }


    /// self^T * o without materialising the transpose (skips zero entries of self).
    pub fn t_matmul(&self, o: &Mat) -> Mat {
        assert_eq!(self.r, o.r, "t_matmul shape mismatch");
        let mut out = Mat::zeros(self.c, o.c);
        for i in 0..self.r {
            let orow = &o.d[i * o.c..(i + 1) * o.c];
            for k in 0..self.c {
                let a = self.d[i * self.c + k];
                if a == 0.0 {
                    continue;
                }
                let drow = &mut out.d[k * o.c..(k + 1) * o.c];
                for j in 0..o.c {
                    drow[j] += a * orow[j];
                }
            }
        }
        out
    }

    /// self * o^T without materialising the transpose.
    pub fn matmul_t(&self, o: &Mat) -> Mat {
        assert_eq!(self.c, o.c, "matmul_t shape mismatch");
        let mut out = Mat::zeros(self.r, o.r);
        for i in 0..self.r {
            let a = &self.d[i * self.c..(i + 1) * self.c];
            for j in 0..o.r {
                let b = &o.d[j * o.c..(j + 1) * o.c];
                let mut s = 0.0;
                for k in 0..self.c {
                    s += a[k] * b[k];
                }
                out.d[i * o.r + j] = s;
            }
        }
        out
    }

    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.c, x.len());
        (0..self.r)
            .map(|i| self.row(i).iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    pub fn plus(&self, o: &Mat) -> Mat {
        assert_eq!((self.r, self.c), (o.r, o.c));
        Mat { r: self.r, c: self.c, d: self.d.iter().zip(&o.d).map(|(a, b)| a + b).collect() }
    }

    pub fn minus(&self, o: &Mat) -> Mat {
        assert_eq!((self.r, self.c), (o.r, o.c));
        Mat { r: self.r, c: self.c, d: self.d.iter().zip(&o.d).map(|(a, b)| a - b).collect() }
    }

    pub fn scale(&self, s: f64) -> Mat {
        Mat { r: self.r, c: self.c, d: self.d.iter().map(|a| a * s).collect() }
    }

    pub fn add_assign(&mut self, o: &Mat) {
        assert_eq!((self.r, self.c), (o.r, o.c));
        for (a, b) in self.d.iter_mut().zip(&o.d) {
            *a += b;
        }
    }

    /// self += alpha * o
    pub fn axpy(&mut self, alpha: f64, o: &Mat) {
        assert_eq!((self.r, self.c), (o.r, o.c));
        for (a, b) in self.d.iter_mut().zip(&o.d) {
            *a += alpha * b;
        }
    }

    pub fn map(&self, f: impl Fn(f64) -> f64) -> Mat {
        Mat { r: self.r, c: self.c, d: self.d.iter().map(|&a| f(a)).collect() }
    }

    /// Frobenius inner product <self, o>.
    pub fn frob_dot(&self, o: &Mat) -> f64 {
        assert_eq!((self.r, self.c), (o.r, o.c));
        self.d.iter().zip(&o.d).map(|(a, b)| a * b).sum()
    }

    pub fn frob_norm(&self) -> f64 {
        self.frob_dot(self).sqrt()
    }

    pub fn row_sums(&self) -> Vec<f64> {
        (0..self.r).map(|i| self.row(i).iter().sum()).collect()
    }

    pub fn col_sums(&self) -> Vec<f64> {
        let mut s = vec![0.0; self.c];
        for i in 0..self.r {
            for j in 0..self.c {
                s[j] += self.d[i * self.c + j];
            }
        }
        s
    }

    pub fn trace(&self) -> f64 {
        (0..self.r.min(self.c)).map(|i| self[(i, i)]).sum()
    }

    pub fn max_abs_diff(&self, o: &Mat) -> f64 {
        assert_eq!((self.r, self.c), (o.r, o.c));
        self.d.iter().zip(&o.d).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    }

    pub fn is_symmetric(&self, tol: f64) -> bool {
        if self.r != self.c {
            return false;
        }
        for i in 0..self.r {
            for j in (i + 1)..self.c {
                if (self[(i, j)] - self[(j, i)]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }
}

/// Cyclic Jacobi eigenvalue algorithm for a real symmetric matrix.
/// Returns eigenvalues in ascending order and the matrix whose *columns* are
/// the corresponding orthonormal eigenvectors.
pub fn jacobi_eigh(a_in: &Mat) -> (Vec<f64>, Mat) {
    assert_eq!(a_in.r, a_in.c);
    let n = a_in.r;
    let mut a = a_in.clone();
    let mut v = Mat::identity(n);
    let total: f64 = a.d.iter().map(|x| x * x).sum();
    for _sweep in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += a[(i, j)] * a[(i, j)];
            }
        }
        if off <= 1e-28 * total.max(1e-300) {
            break;
        }
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let apq = a[(p, q)];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[(q, q)] - a[(p, p)]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[(k, p)];
                    let akq = a[(k, q)];
                    a[(k, p)] = c * akp - s * akq;
                    a[(k, q)] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[(p, k)];
                    let aqk = a[(q, k)];
                    a[(p, k)] = c * apk - s * aqk;
                    a[(q, k)] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[(k, p)];
                    let vkq = v[(k, q)];
                    v[(k, p)] = c * vkp - s * vkq;
                    v[(k, q)] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| a[(i, i)].partial_cmp(&a[(j, j)]).unwrap());
    let values: Vec<f64> = idx.iter().map(|&i| a[(i, i)]).collect();
    let vectors = Mat::from_fn(n, n, |r, c| v[(r, idx[c])]);
    (values, vectors)
}

// ------------------------------------------------------------------- complex

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };
    pub const ONE: Complex = Complex { re: 1.0, im: 0.0 };

    pub fn new(re: f64, im: f64) -> Self {
        Complex { re, im }
    }
    pub fn conj(self) -> Self {
        Complex::new(self.re, -self.im)
    }
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    pub fn exp(self) -> Self {
        let e = self.re.exp();
        Complex::new(e * self.im.cos(), e * self.im.sin())
    }
    pub fn recip(self) -> Self {
        let n = self.norm_sqr();
        Complex::new(self.re / n, -self.im / n)
    }
    pub fn powi(self, n: i64) -> Self {
        let mut base = if n < 0 { self.recip() } else { self };
        let mut e = n.unsigned_abs();
        let mut acc = Complex::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base;
            }
            base = base * base;
            e >>= 1;
        }
        acc
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, o: Complex) -> Complex {
        Complex::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for Complex {
    type Output = Complex;
    fn sub(self, o: Complex) -> Complex {
        Complex::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for Complex {
    type Output = Complex;
    fn mul(self, o: Complex) -> Complex {
        Complex::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}
impl Mul<f64> for Complex {
    type Output = Complex;
    fn mul(self, o: f64) -> Complex {
        Complex::new(self.re * o, self.im * o)
    }
}
impl Div for Complex {
    type Output = Complex;
    fn div(self, o: Complex) -> Complex {
        self * o.recip()
    }
}
impl Neg for Complex {
    type Output = Complex;
    fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
}

/// Dense square complex matrix (row-major) with an LU-based determinant.
#[derive(Clone, Debug)]
pub struct CMat {
    pub n: usize,
    pub d: Vec<Complex>,
}

impl CMat {
    pub fn identity(n: usize) -> Self {
        let mut d = vec![Complex::ZERO; n * n];
        for i in 0..n {
            d[i * n + i] = Complex::ONE;
        }
        CMat { n, d }
    }

    /// Determinant by Gaussian elimination with partial pivoting.
    pub fn det(mut self) -> Complex {
        let n = self.n;
        let mut det = Complex::ONE;
        for col in 0..n {
            let mut piv = col;
            let mut best = self.d[col * n + col].abs();
            for r in (col + 1)..n {
                let v = self.d[r * n + col].abs();
                if v > best {
                    best = v;
                    piv = r;
                }
            }
            if best == 0.0 {
                return Complex::ZERO;
            }
            if piv != col {
                for k in 0..n {
                    self.d.swap(col * n + k, piv * n + k);
                }
                det = -det;
            }
            let p = self.d[col * n + col];
            det = det * p;
            for r in (col + 1)..n {
                let f = self.d[r * n + col] / p;
                if f.re == 0.0 && f.im == 0.0 {
                    continue;
                }
                for k in col..n {
                    let v = self.d[col * n + k];
                    self.d[r * n + k] = self.d[r * n + k] - f * v;
                }
            }
        }
        det
    }
}
