//! Intel MKL PARDISO with the settings of `pypardiso` (Brightway's solver on x86):
//! real unsymmetric matrix (mtype 11), every `iparm` at its MKL default (nested
//! dissection, scaling and weighted matching on, pivot perturbation 1e-13, two steps of
//! iterative refinement), CSR input.

// This file calls into C. The pointers are those of vectors that live through the call, with
// the lengths the interface asks for, or the handle the library's own constructor gave.
#![allow(unsafe_code, clippy::undocumented_unsafe_blocks)]

use super::LuSolver;
use fastlca_solver::Csc;
use std::os::raw::{c_int, c_void};
use std::sync::Mutex;

unsafe extern "C" {
    fn pardiso(
        pt: *mut *mut c_void,
        maxfct: *const c_int,
        mnum: *const c_int,
        mtype: *const c_int,
        phase: *const c_int,
        n: *const c_int,
        a: *const f64,
        ia: *const c_int,
        ja: *const c_int,
        perm: *mut c_int,
        nrhs: *const c_int,
        iparm: *mut c_int,
        msglvl: *const c_int,
        b: *mut f64,
        x: *mut f64,
        error: *mut c_int,
    );
}

struct State {
    pt: [*mut c_void; 64],
    iparm: [c_int; 64],
    analyzed: bool,
}

pub struct Pardiso {
    n: c_int,
    // A in CSR, one-based (what pypardiso hands over after `A.tocsr()`)
    ia: Vec<c_int>,
    ja: Vec<c_int>,
    /// position in the CSC value array of each CSR entry
    from: Vec<usize>,
    vals: Vec<f64>,
    // PARDISO's handle is not safe for concurrent calls: solves are serialized (a block
    // of right-hand sides is solved in parallel inside MKL)
    st: Mutex<State>,
}
unsafe impl Send for Pardiso {}
unsafe impl Sync for Pardiso {}

impl Pardiso {
    pub fn new() -> Self {
        Pardiso {
            n: 0,
            ia: Vec::new(),
            ja: Vec::new(),
            from: Vec::new(),
            vals: Vec::new(),
            st: Mutex::new(State {
                pt: [std::ptr::null_mut(); 64],
                iparm: [0; 64],
                analyzed: false,
            }),
        }
    }

    fn call(&self, st: &mut State, phase: c_int, nrhs: c_int, b: *mut f64, x: *mut f64) -> c_int {
        let (maxfct, mnum, mtype, msglvl) = (1, 1, 11, 0);
        let mut err = 0;
        let mut perm = 0;
        unsafe {
            pardiso(
                st.pt.as_mut_ptr(),
                &maxfct,
                &mnum,
                &mtype,
                &phase,
                &self.n,
                self.vals.as_ptr(),
                self.ia.as_ptr(),
                self.ja.as_ptr(),
                &mut perm,
                &nrhs,
                st.iparm.as_mut_ptr(),
                &msglvl,
                b,
                x,
                &mut err,
            )
        };
        err
    }

    fn load_values(&mut self, a: &Csc) {
        for (v, &p) in self.vals.iter_mut().zip(&self.from) {
            *v = a.values()[p];
        }
    }
}

impl LuSolver for Pardiso {
    fn load_pattern(&mut self, a: &Csc) {
        let n = a.n();
        let nnz = a.values().len();
        let mut cnt = vec![0usize; n + 1];
        for &i in a.rowidx() {
            cnt[i + 1] += 1;
        }
        for i in 0..n {
            cnt[i + 1] += cnt[i];
        }
        let mut next = cnt.clone();
        self.ja = vec![0; nnz];
        self.from = vec![0; nnz];
        for j in 0..n {
            for p in a.colptr()[j]..a.colptr()[j + 1] {
                let q = next[a.rowidx()[p]];
                next[a.rowidx()[p]] += 1;
                self.ja[q] = j as c_int + 1;
                self.from[q] = p;
            }
        }
        self.ia = cnt.iter().map(|&c| c as c_int + 1).collect();
        self.vals = vec![0.0; nnz];
        self.n = n as c_int;
    }
    fn analyze(&mut self, a: &Csc) {
        self.load_values(a);
        let mut st = self.st.lock().unwrap();
        if st.analyzed {
            let e = self.call(&mut st, -1, 1, std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(e, 0, "pardiso release error {e}");
            st.pt = [std::ptr::null_mut(); 64];
        }
        st.iparm = [0; 64];
        let e = self.call(&mut st, 11, 1, std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(e, 0, "pardiso analysis error {e}");
        st.analyzed = true;
    }
    fn factor(&mut self, a: &Csc) {
        self.load_values(a);
        let mut st = self.st.lock().unwrap();
        let e = self.call(&mut st, 22, 1, std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(e, 0, "pardiso factorization error {e}");
    }
    fn lu_nnz(&self) -> usize {
        // iparm(18): non-zeros in the factors, reported after the analysis
        self.st.lock().unwrap().iparm[17].max(0) as usize
    }
    fn solve(&self, a: &Csc, b: &mut [f64], k: usize, transpose: bool) {
        let mut x = vec![0f64; a.n() * k];
        let mut st = self.st.lock().unwrap();
        st.iparm[11] = if transpose { 2 } else { 0 };
        let e = self.call(&mut st, 33, k as c_int, b.as_mut_ptr(), x.as_mut_ptr());
        assert_eq!(e, 0, "pardiso solve error {e}");
        drop(st);
        b.copy_from_slice(&x);
    }
}

impl Drop for Pardiso {
    fn drop(&mut self) {
        let mut st = self.st.lock().unwrap();
        if st.analyzed {
            self.call(&mut st, -1, 1, std::ptr::null_mut(), std::ptr::null_mut());
        }
    }
}
