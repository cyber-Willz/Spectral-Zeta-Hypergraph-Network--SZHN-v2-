//! Section 1 of the axioms: Hilbert spaces over K in {R, C}.
//!
//! The only formally *axiomatic* object in the document. We implement the
//! finite-dimensional weighted spaces l2(V, w) (K = R and K = C) and an
//! empirical axiom checker that measures the residual of every axiom group:
//! vector-space axioms, inner-product axioms, and completeness.
//!
//! The network uses `RealHilbert::weighted(degrees)` as its feature space: the
//! random-walk Laplacian is self-adjoint exactly in l2(V, d).

use crate::linalg::{Complex, Mat};
use crate::rng::Rng;

#[derive(Clone, Debug, Default)]
pub struct AxiomReport {
    /// Max residual over associativity, commutativity, distributivity,
    /// scalar identity and additive inverse.
    pub vector_space: f64,
    /// Linearity of <.,.> in the first argument.
    pub linearity: f64,
    /// Conjugate symmetry <x,y> = conj(<y,x>).
    pub symmetry: f64,
    /// min over samples of <x,x> (must be > 0 for x != 0).
    pub min_self_inner: f64,
    /// |<0,0>|.
    pub definiteness: f64,
    /// max(0, |<x,y>| - ||x|| ||y||): Cauchy-Schwarz violation.
    pub cauchy_schwarz: f64,
    /// Parallelogram law residual (holds iff the norm comes from an inner product).
    pub parallelogram: f64,
    /// Distance of a Cauchy partial-sum sequence to its limit (completeness probe).
    pub completeness: f64,
}

impl AxiomReport {
    pub fn max_residual(&self) -> f64 {
        [
            self.vector_space,
            self.linearity,
            self.symmetry,
            self.definiteness,
            self.cauchy_schwarz,
            self.parallelogram,
            self.completeness,
        ]
        .iter()
        .cloned()
        .fold(0.0, f64::max)
    }

    pub fn passes(&self, tol: f64) -> bool {
        self.max_residual() <= tol && self.min_self_inner > 0.0
    }
}

fn maxdiff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

// ------------------------------------------------------------------ real case

/// l2(V, w) over R with <x,y> = sum_i w_i x_i y_i, all w_i > 0.
#[derive(Clone, Debug)]
pub struct RealHilbert {
    pub w: Vec<f64>,
}

impl RealHilbert {
    pub fn euclidean(n: usize) -> Self {
        RealHilbert { w: vec![1.0; n] }
    }

    pub fn weighted(w: Vec<f64>) -> Self {
        assert!(w.iter().all(|&x| x > 0.0), "weights must be positive");
        RealHilbert { w }
    }

    pub fn dim(&self) -> usize {
        self.w.len()
    }

    pub fn inner(&self, x: &[f64], y: &[f64]) -> f64 {
        x.iter().zip(y).zip(&self.w).map(|((a, b), w)| w * a * b).sum()
    }

    pub fn norm(&self, x: &[f64]) -> f64 {
        self.inner(x, x).sqrt()
    }

    pub fn dist(&self, x: &[f64], y: &[f64]) -> f64 {
        let d: Vec<f64> = x.iter().zip(y).map(|(a, b)| a - b).collect();
        self.norm(&d)
    }

    pub fn add(&self, x: &[f64], y: &[f64]) -> Vec<f64> {
        x.iter().zip(y).map(|(a, b)| a + b).collect()
    }

    pub fn scale(&self, a: f64, x: &[f64]) -> Vec<f64> {
        x.iter().map(|v| a * v).collect()
    }

    /// Completeness probe: partial sums x_N = sum_{k<=N} r^k v form a Cauchy
    /// sequence; return its distance to the limit v/(1-r), relative to ||v||.
    pub fn completeness_probe(&self, rng: &mut Rng) -> f64 {
        let n = self.dim();
        let v = rng.normal_vec(n);
        let r = 0.5;
        let mut x = vec![0.0; n];
        let mut p = 1.0;
        for _ in 0..60 {
            for i in 0..n {
                x[i] += p * v[i];
            }
            p *= r;
        }
        let lim = self.scale(1.0 / (1.0 - r), &v);
        self.dist(&x, &lim) / self.norm(&v).max(1e-300)
    }

    pub fn check_axioms(&self, rng: &mut Rng, samples: usize) -> AxiomReport {
        let n = self.dim();
        let mut rep = AxiomReport { min_self_inner: f64::INFINITY, ..Default::default() };
        for _ in 0..samples {
            let x = rng.normal_vec(n);
            let y = rng.normal_vec(n);
            let z = rng.normal_vec(n);
            let a = rng.normal();
            let b = rng.normal();
            // vector-space axioms
            let mut vs = maxdiff(&self.add(&x, &y), &self.add(&y, &x));
            vs = vs.max(maxdiff(&self.add(&self.add(&x, &y), &z), &self.add(&x, &self.add(&y, &z))));
            vs = vs.max(maxdiff(
                &self.scale(a, &self.add(&x, &y)),
                &self.add(&self.scale(a, &x), &self.scale(a, &y)),
            ));
            vs = vs.max(maxdiff(
                &self.scale(a + b, &x),
                &self.add(&self.scale(a, &x), &self.scale(b, &x)),
            ));
            vs = vs.max(maxdiff(&self.scale(a, &self.scale(b, &x)), &self.scale(a * b, &x)));
            vs = vs.max(maxdiff(&self.scale(1.0, &x), &x));
            vs = vs.max(maxdiff(&self.add(&x, &self.scale(-1.0, &x)), &vec![0.0; n]));
            rep.vector_space = rep.vector_space.max(vs);
            // inner-product axioms
            let lhs = self.inner(&self.add(&self.scale(a, &x), &self.scale(b, &y)), &z);
            let rhs = a * self.inner(&x, &z) + b * self.inner(&y, &z);
            rep.linearity = rep.linearity.max((lhs - rhs).abs() / (1.0 + lhs.abs()));
            rep.symmetry = rep.symmetry.max((self.inner(&x, &y) - self.inner(&y, &x)).abs());
            rep.min_self_inner = rep.min_self_inner.min(self.inner(&x, &x));
            let cs = self.inner(&x, &y).abs() - self.norm(&x) * self.norm(&y);
            rep.cauchy_schwarz = rep.cauchy_schwarz.max(cs.max(0.0));
            let s = self.add(&x, &y);
            let d: Vec<f64> = x.iter().zip(&y).map(|(p, q)| p - q).collect();
            let par = self.inner(&s, &s) + self.inner(&d, &d)
                - 2.0 * self.inner(&x, &x)
                - 2.0 * self.inner(&y, &y);
            let scale = 1.0 + self.inner(&x, &x) + self.inner(&y, &y);
            rep.parallelogram = rep.parallelogram.max(par.abs() / scale);
        }
        rep.definiteness = self.inner(&vec![0.0; n], &vec![0.0; n]).abs();
        rep.completeness = self.completeness_probe(rng);
        rep
    }

    /// Modified Gram-Schmidt in this space; drops (numerically) dependent vectors.
    pub fn gram_schmidt(&self, vs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut out: Vec<Vec<f64>> = Vec::new();
        for v in vs {
            let mut u = v.clone();
            for _pass in 0..2 {
                for e in &out {
                    let c = self.inner(&u, e);
                    for i in 0..u.len() {
                        u[i] -= c * e[i];
                    }
                }
            }
            let nrm = self.norm(&u);
            if nrm > 1e-10 {
                out.push(u.iter().map(|a| a / nrm).collect());
            }
        }
        out
    }

    /// Fourier coefficients <x, e_i> with respect to an orthonormal system.
    pub fn coefficients(&self, x: &[f64], onb: &[Vec<f64>]) -> Vec<f64> {
        onb.iter().map(|e| self.inner(x, e)).collect()
    }

    /// Orthogonal projection onto span(onb) (onb must be orthonormal).
    pub fn project(&self, x: &[f64], onb: &[Vec<f64>]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        for e in onb {
            let c = self.inner(x, e);
            for i in 0..out.len() {
                out[i] += c * e[i];
            }
        }
        out
    }

    /// | ||x||^2 - sum_i <x,e_i>^2 |; zero for a *complete* orthonormal basis (Parseval).
    pub fn parseval_residual(&self, x: &[f64], onb: &[Vec<f64>]) -> f64 {
        let s: f64 = self.coefficients(x, onb).iter().map(|c| c * c).sum();
        (self.inner(x, x) - s).abs()
    }

    /// max over random pairs of |<Ax,y> - <x,Ay>|, relative; zero iff A is self-adjoint here.
    pub fn self_adjoint_residual(&self, a: &Mat, rng: &mut Rng, samples: usize) -> f64 {
        let n = self.dim();
        let mut worst: f64 = 0.0;
        for _ in 0..samples {
            let x = rng.normal_vec(n);
            let y = rng.normal_vec(n);
            let l = self.inner(&a.matvec(&x), &y);
            let r = self.inner(&x, &a.matvec(&y));
            worst = worst.max((l - r).abs() / (1.0 + l.abs()));
        }
        worst
    }
}

// --------------------------------------------------------------- complex case

/// l2(V, w) over C with <x,y> = sum_i w_i x_i conj(y_i) (linear in the first argument).
#[derive(Clone, Debug)]
pub struct ComplexHilbert {
    pub w: Vec<f64>,
}

impl ComplexHilbert {
    pub fn weighted(w: Vec<f64>) -> Self {
        assert!(w.iter().all(|&x| x > 0.0));
        ComplexHilbert { w }
    }

    pub fn dim(&self) -> usize {
        self.w.len()
    }

    pub fn inner(&self, x: &[Complex], y: &[Complex]) -> Complex {
        let mut s = Complex::ZERO;
        for i in 0..x.len() {
            s = s + (x[i] * y[i].conj()) * self.w[i];
        }
        s
    }

    pub fn norm(&self, x: &[Complex]) -> f64 {
        self.inner(x, x).re.max(0.0).sqrt()
    }

    fn rand_vec(&self, rng: &mut Rng) -> Vec<Complex> {
        (0..self.dim()).map(|_| Complex::new(rng.normal(), rng.normal())).collect()
    }

    fn cdiff(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max)
    }

    fn add(x: &[Complex], y: &[Complex]) -> Vec<Complex> {
        x.iter().zip(y).map(|(a, b)| *a + *b).collect()
    }

    fn scale(a: Complex, x: &[Complex]) -> Vec<Complex> {
        x.iter().map(|v| a * *v).collect()
    }

    pub fn check_axioms(&self, rng: &mut Rng, samples: usize) -> AxiomReport {
        let n = self.dim();
        let mut rep = AxiomReport { min_self_inner: f64::INFINITY, ..Default::default() };
        let zero = vec![Complex::ZERO; n];
        for _ in 0..samples {
            let x = self.rand_vec(rng);
            let y = self.rand_vec(rng);
            let z = self.rand_vec(rng);
            let a = Complex::new(rng.normal(), rng.normal());
            let b = Complex::new(rng.normal(), rng.normal());
            let mut vs = Self::cdiff(&Self::add(&x, &y), &Self::add(&y, &x));
            vs = vs.max(Self::cdiff(
                &Self::add(&Self::add(&x, &y), &z),
                &Self::add(&x, &Self::add(&y, &z)),
            ));
            vs = vs.max(Self::cdiff(
                &Self::scale(a, &Self::add(&x, &y)),
                &Self::add(&Self::scale(a, &x), &Self::scale(a, &y)),
            ));
            vs = vs.max(Self::cdiff(
                &Self::scale(a + b, &x),
                &Self::add(&Self::scale(a, &x), &Self::scale(b, &x)),
            ));
            vs = vs.max(Self::cdiff(&Self::scale(a, &Self::scale(b, &x)), &Self::scale(a * b, &x)));
            vs = vs.max(Self::cdiff(&Self::scale(Complex::ONE, &x), &x));
            vs = vs.max(Self::cdiff(&Self::add(&x, &Self::scale(-Complex::ONE, &x)), &zero));
            rep.vector_space = rep.vector_space.max(vs);
            let lhs = self.inner(&Self::add(&Self::scale(a, &x), &Self::scale(b, &y)), &z);
            let rhs = a * self.inner(&x, &z) + b * self.inner(&y, &z);
            rep.linearity = rep.linearity.max((lhs - rhs).abs() / (1.0 + lhs.abs()));
            rep.symmetry = rep.symmetry.max((self.inner(&x, &y) - self.inner(&y, &x).conj()).abs());
            rep.min_self_inner = rep.min_self_inner.min(self.inner(&x, &x).re);
            rep.definiteness = rep.definiteness.max(self.inner(&x, &x).im.abs());
            let cs = self.inner(&x, &y).abs() - self.norm(&x) * self.norm(&y);
            rep.cauchy_schwarz = rep.cauchy_schwarz.max(cs.max(0.0));
            let s = Self::add(&x, &y);
            let d = Self::add(&x, &Self::scale(-Complex::ONE, &y));
            let par = self.inner(&s, &s).re + self.inner(&d, &d).re
                - 2.0 * self.inner(&x, &x).re
                - 2.0 * self.inner(&y, &y).re;
            let sc = 1.0 + self.inner(&x, &x).re + self.inner(&y, &y).re;
            rep.parallelogram = rep.parallelogram.max(par.abs() / sc);
        }
        rep.definiteness = rep.definiteness.max(self.inner(&zero, &zero).abs());
        // Finite-dimensional => complete; probe with a geometric partial-sum sequence.
        let v = self.rand_vec(rng);
        let mut x = vec![Complex::ZERO; n];
        let mut p = 1.0;
        for _ in 0..60 {
            for i in 0..n {
                x[i] = x[i] + v[i] * p;
            }
            p *= 0.5;
        }
        let lim: Vec<Complex> = v.iter().map(|c| *c * 2.0).collect();
        let diff: Vec<Complex> = x.iter().zip(&lim).map(|(a, b)| *a - *b).collect();
        rep.completeness = self.norm(&diff) / self.norm(&v).max(1e-300);
        rep
    }
}
