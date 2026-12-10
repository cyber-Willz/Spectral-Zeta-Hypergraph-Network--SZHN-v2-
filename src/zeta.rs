//! Section 7 of the axioms: the Riemann zeta function.
//!
//! Provides
//!  * Dirichlet-series coefficients c_n(s) = Re(n^{-s}) = n^{-sigma} cos(t ln n) and
//!    their derivatives w.r.t. (sigma, t) -- these are the *learnable filter taps* of the network;
//!  * the Dirichlet series and Euler product (agree for Re s > 1);
//!  * Borwein's algorithm for zeta(s) in the critical strip, used to verify the
//!    first non-trivial zeros that initialise the network's filter heads.
//!
//! The Riemann hypothesis is an open conjecture: nothing here proves or
//! assumes it. Only the critical line Re(s) = 1/2 is used, as an initialisation
//! and an optional anchor for the learnable exponent.

use crate::linalg::Complex;

/// Imaginary parts of the first five non-trivial zeros of zeta on Re(s) = 1/2.
pub const ZETA_ZERO_IM: [f64; 5] = [14.134725141734693, 21.022039638771555, 25.010857580145688, 30.424876125859513, 32.935061587739189];

/// (c_n, dc_n/dsigma, dc_n/dt) for c_n = n^{-sigma} cos(t ln n), n >= 1.
pub fn dirichlet_coeff(n: usize, sigma: f64, t: f64) -> (f64, f64, f64) {
    let ln = (n as f64).ln();
    let mag = (-sigma * ln).exp();
    let c = mag * (t * ln).cos();
    (c, -ln * c, -ln * mag * (t * ln).sin())
}

/// n^{-s} for complex s.
pub fn n_pow_neg_s(n: usize, s: Complex) -> Complex {
    let ln = (n as f64).ln();
    // exp(-s ln n)
    Complex::new(-s.re * ln, -s.im * ln).exp()
}

/// Truncated Dirichlet series sum_{n<=N} n^{-s}.
pub fn zeta_dirichlet_partial(s: Complex, n_terms: usize) -> Complex {
    let mut acc = Complex::ZERO;
    for n in 1..=n_terms {
        acc = acc + n_pow_neg_s(n, s);
    }
    acc
}

pub fn primes_upto(n: usize) -> Vec<usize> {
    let mut sieve = vec![true; n + 1];
    let mut ps = vec![];
    for i in 2..=n {
        if sieve[i] {
            ps.push(i);
            let mut j = i * i;
            while j <= n {
                sieve[j] = false;
                j += i;
            }
        }
    }
    ps
}

/// Truncated Euler product prod_{p<=P} 1/(1 - p^{-s}).
pub fn zeta_euler_partial(s: Complex, prime_bound: usize) -> Complex {
    let mut acc = Complex::ONE;
    for p in primes_upto(prime_bound) {
        let term = Complex::ONE - n_pow_neg_s(p, s);
        acc = acc / term;
    }
    acc
}

/// Borwein's algorithm (2 in his 1991 paper) for zeta(s), valid for Re(s) >= 1/2, s != 1.
/// Accuracy ~ 3^{-n}-ish scaled by |Gamma(s)|^{-1}; n = 40 is ample for |Im s| < 50.
pub fn zeta_borwein(s: Complex, n: usize) -> Complex {
    // d_k = n * sum_{i=0}^{k} (n+i-1)! 4^i / ((n-i)! (2i)!), built from term ratios.
    let mut d = vec![0.0f64; n + 1];
    let mut term = 1.0f64; // i = 0 term equals 1
    let mut acc = 0.0f64;
    for i in 0..=n {
        acc += term;
        d[i] = acc;
        if i < n {
            let fi = i as f64;
            term *= 4.0 * (n as f64 + fi) * (n as f64 - fi) / ((2.0 * fi + 1.0) * (2.0 * fi + 2.0));
        }
    }
    let dn = d[n];
    let mut sum = Complex::ZERO;
    for k in 0..n {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let coeff = sign * (d[k] - dn);
        sum = sum + n_pow_neg_s(k + 1, s) * coeff;
    }
    // 2^{1-s} = exp((1-s) ln 2)
    let two_pow = Complex::new((1.0 - s.re) * std::f64::consts::LN_2, -s.im * std::f64::consts::LN_2).exp();
    let denom = (Complex::ONE - two_pow) * dn;
    Complex::new(-1.0, 0.0) * sum / denom
}
