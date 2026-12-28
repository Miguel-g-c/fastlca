//! Dense LAPACK getrf/getrs/getri, of the LAPACK the build links: what openLCA does for
//! systems below 5,000 processes or for "eager" results (full inversion).

// This file calls into C. The pointers are those of vectors that live through the call, with
// the lengths the interface asks for, or the handle the library's own constructor gave.
#![allow(unsafe_code, clippy::undocumented_unsafe_blocks)]

use super::LuSolver;
use fastlca_solver::Csc;
use std::os::raw::{c_char, c_int};

unsafe extern "C" {
    fn dgetrf_(
        m: *const c_int,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        ipiv: *mut c_int,
        info: *mut c_int,
    );
    fn dgetrs_(
        trans: *const c_char,
        n: *const c_int,
        nrhs: *const c_int,
        a: *const f64,
        lda: *const c_int,
        ipiv: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
        info: *mut c_int,
    );
    fn dgetri_(
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        ipiv: *const c_int,
        work: *mut f64,
        lwork: *const c_int,
        info: *mut c_int,
    );
}
fn to_dense(a: &Csc) -> Vec<f64> {
    let n = a.n();
    let mut d = vec![0f64; n * n];
    for j in 0..n {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            d[j * n + a.rowidx()[p]] = a.values()[p];
        }
    }
    d
}

pub struct DenseLapack {
    n: usize,
    lu: Vec<f64>,
    ipiv: Vec<c_int>,
}

impl DenseLapack {
    pub fn new() -> Self {
        DenseLapack { n: 0, lu: vec![], ipiv: vec![] }
    }
}

impl LuSolver for DenseLapack {
    fn analyze(&mut self, _a: &Csc) {}
    fn factor(&mut self, a: &Csc) {
        self.n = a.n();
        self.lu = to_dense(a);
        self.ipiv = vec![0; a.n()];
        let n = a.n() as c_int;
        let mut info = 0;
        unsafe { dgetrf_(&n, &n, self.lu.as_mut_ptr(), &n, self.ipiv.as_mut_ptr(), &mut info) };
        assert_eq!(info, 0, "dgetrf info {info}");
    }
    fn lu_nnz(&self) -> usize {
        self.n * self.n
    }
    fn solve(&self, a: &Csc, b: &mut [f64], k: usize, transpose: bool) {
        let n = a.n() as c_int;
        let nrhs = k as c_int;
        let t: c_char = if transpose { b'T' as c_char } else { b'N' as c_char };
        let mut info = 0;
        unsafe {
            dgetrs_(
                &t,
                &n,
                &nrhs,
                self.lu.as_ptr(),
                &n,
                self.ipiv.as_ptr(),
                b.as_mut_ptr(),
                &n,
                &mut info,
            )
        };
        assert_eq!(info, 0, "dgetrs info {info}");
    }
    fn native_inverse(&self) -> Option<f64> {
        let n = self.n as c_int;
        // getri overwrites the factors, so a program that keeps them copies them: not timed
        let mut inv = self.lu.clone();
        let lwork = (64 * self.n) as c_int;
        let mut work = vec![0f64; lwork as usize];
        let mut info = 0;
        let clock = std::time::Instant::now();
        unsafe {
            dgetri_(
                &n,
                inv.as_mut_ptr(),
                &n,
                self.ipiv.as_ptr(),
                work.as_mut_ptr(),
                &lwork,
                &mut info,
            )
        };
        assert_eq!(info, 0, "dgetri info {info}");
        let seconds = clock.elapsed().as_secs_f64();
        std::hint::black_box(&inv);
        Some(seconds)
    }
}
