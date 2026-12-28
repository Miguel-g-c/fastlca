//! SuiteSparse: UMFPACK, KLU and, for a test of the solver's own, the AMD ordering.

// This file calls into C. The pointers are those of vectors that live through the call, with
// the lengths the interface asks for, or the handle the library's own constructor gave.
#![allow(unsafe_code, clippy::undocumented_unsafe_blocks)]

use super::LuSolver;
use fastlca_solver::Csc;
use std::os::raw::{c_int, c_void};

unsafe extern "C" {
    fn suitesparse_version(part: c_int) -> c_int;

    fn umf_new() -> *mut c_void;
    fn umf_set(ctx: *mut c_void, symmetric: c_int, refinement_steps: c_int);
    fn umf_symbolic(
        c: *mut c_void,
        n: c_int,
        ap: *const c_int,
        ai: *const c_int,
        ax: *const f64,
    ) -> c_int;
    fn umf_numeric(c: *mut c_void, ap: *const c_int, ai: *const c_int, ax: *const f64) -> c_int;
    fn umf_wsolve(
        c: *const c_void,
        transpose: c_int,
        ap: *const c_int,
        ai: *const c_int,
        ax: *const f64,
        x: *mut f64,
        b: *const f64,
        wi: *mut c_int,
        w: *mut f64,
    ) -> c_int;
    fn umf_lu_nnz(c: *const c_void) -> i64;
    fn umf_free(c: *mut c_void);

    fn kl_new() -> *mut c_void;
    fn kl_unscaled(c: *mut c_void);
    fn kl_analyze(c: *mut c_void, n: c_int, ap: *mut c_int, ai: *mut c_int) -> c_int;
    fn kl_factor(c: *mut c_void, ap: *mut c_int, ai: *mut c_int, ax: *mut f64) -> c_int;
    fn kl_refactor(c: *mut c_void, ap: *mut c_int, ai: *mut c_int, ax: *mut f64) -> c_int;
    fn kl_solve(c: *mut c_void, transpose: c_int, ldim: c_int, nrhs: c_int, b: *mut f64) -> c_int;
    fn kl_factor_shared(
        dst: *mut c_void,
        src: *const c_void,
        ap: *mut c_int,
        ai: *mut c_int,
        ax: *mut f64,
    ) -> c_int;
    fn kl_lu_nnz(c: *const c_void) -> i64;
    fn kl_free(c: *mut c_void);
    fn kl_free_borrowed(c: *mut c_void);
    // SuiteSparse's own entry point, 32-bit integers (amd.h)
    #[link_name = "amd_order"]
    fn ss_amd_order(
        n: i32,
        ap: *const i32,
        ai: *const i32,
        p: *mut i32,
        control: *mut f64,
        info: *mut f64,
    ) -> c_int;
}

/// The version of the SuiteSparse this program links.
pub fn version() -> String {
    let part = |i| unsafe { suitesparse_version(i) };
    format!("{}.{}.{}", part(0), part(1), part(2))
}

/// The column pointers and the row indices as i32, for the C interfaces of SuiteSparse. A
/// value above `i32::MAX` wraps.
fn to_i32_indices(a: &Csc) -> (Vec<i32>, Vec<i32>) {
    (a.colptr().iter().map(|&x| x as i32).collect(), a.rowidx().iter().map(|&x| x as i32).collect())
}

/// What SuiteSparse AMD reports beside the order (amd.h, `Info`).
pub struct AmdInfo {
    /// `AMD_OK_BUT_JUMBLED`: a column was unsorted or held an entry twice
    pub jumbled: bool,
    /// rows set aside as dense and ordered last
    pub ndense: usize,
    /// garbage collections of the workspace
    pub compactions: usize,
}

/// SuiteSparse AMD with its two controls given, on the pattern of A + Aᵀ: the reference
/// that the solver's own AMD, a port of it, is checked against (tests/amd.rs).
pub fn suitesparse_amd(
    n: usize,
    colptr: &[usize],
    rowidx: &[usize],
    dense: f64,
    aggressive: bool,
) -> (Vec<usize>, AmdInfo) {
    let ap: Vec<i32> = colptr.iter().map(|&x| x as i32).collect();
    let ai: Vec<i32> = rowidx.iter().map(|&x| x as i32).collect();
    let mut p = vec![0i32; n];
    // amd.h: AMD_CONTROL = 5 with AMD_DENSE = 0 and AMD_AGGRESSIVE = 1; AMD_INFO = 20
    let mut control = [dense, f64::from(u8::from(aggressive)), 0.0, 0.0, 0.0];
    let mut info = [0f64; 20];
    let status = unsafe {
        ss_amd_order(
            n as i32,
            ap.as_ptr(),
            ai.as_ptr(),
            p.as_mut_ptr(),
            control.as_mut_ptr(),
            info.as_mut_ptr(),
        )
    };
    assert!(status >= 0, "amd status {status}");
    // AMD_OK_BUT_JUMBLED = 1, AMD_NDENSE = 6, AMD_NCMPA = 8
    (
        p.into_iter().map(|x| x as usize).collect(),
        AmdInfo { jumbled: status == 1, ndense: info[6] as usize, compactions: info[8] as usize },
    )
}

pub struct Umfpack {
    ctx: *mut c_void,
    ap: Vec<c_int>,
    ai: Vec<c_int>,
}

unsafe impl Send for Umfpack {}
unsafe impl Sync for Umfpack {}

impl Umfpack {
    /// UMFPACK's defaults: it chooses the strategy, and refines each solve in up to 2 steps.
    pub fn new() -> Self {
        Umfpack { ctx: unsafe { umf_new() }, ap: vec![], ai: vec![] }
    }

    /// With the symmetric or the unsymmetric strategy, and at most this many steps of
    /// refinement. With 0, a solve is what the factors give.
    pub fn with(symmetric: bool, refinement_steps: c_int) -> Self {
        let solver = Umfpack::new();
        unsafe { umf_set(solver.ctx, symmetric as c_int, refinement_steps) };
        solver
    }
}

impl Drop for Umfpack {
    fn drop(&mut self) {
        unsafe { umf_free(self.ctx) }
    }
}

impl LuSolver for Umfpack {
    fn load_pattern(&mut self, a: &Csc) {
        (self.ap, self.ai) = to_i32_indices(a);
    }
    fn analyze(&mut self, a: &Csc) {
        let status = unsafe {
            umf_symbolic(
                self.ctx,
                a.n() as c_int,
                self.ap.as_ptr(),
                self.ai.as_ptr(),
                a.values().as_ptr(),
            )
        };
        assert_eq!(status, 0, "umfpack symbolic status {status}");
    }
    fn factor(&mut self, a: &Csc) {
        let status = unsafe {
            umf_numeric(self.ctx, self.ap.as_ptr(), self.ai.as_ptr(), a.values().as_ptr())
        };
        assert!(status >= 0, "umfpack numeric status {status}");
    }
    fn lu_nnz(&self) -> usize {
        unsafe { umf_lu_nnz(self.ctx) as usize }
    }
    fn solve(&self, a: &Csc, b: &mut [f64], k: usize, transpose: bool) {
        let n = a.n();
        let mut wi = vec![0 as c_int; n];
        let mut w = vec![0f64; 5 * n];
        let mut x = vec![0f64; n];
        for c in 0..k {
            let col = &mut b[c * n..(c + 1) * n];
            let status = unsafe {
                umf_wsolve(
                    self.ctx,
                    transpose as c_int,
                    self.ap.as_ptr(),
                    self.ai.as_ptr(),
                    a.values().as_ptr(),
                    x.as_mut_ptr(),
                    col.as_ptr(),
                    wi.as_mut_ptr(),
                    w.as_mut_ptr(),
                )
            };
            assert!(status >= 0, "umfpack solve status {status}");
            col.copy_from_slice(&x);
        }
    }
}

/// KLU asks for a mutable pointer to the values and only reads them.
fn values(a: &Csc) -> *mut f64 {
    a.values().as_ptr().cast_mut()
}

pub struct Klu {
    ctx: *mut c_void,
    borrowed: bool,
    ap: Vec<c_int>,
    ai: Vec<c_int>,
}

unsafe impl Send for Klu {}
unsafe impl Sync for Klu {}

impl Klu {
    pub fn new() -> Self {
        Klu { ctx: unsafe { kl_new() }, borrowed: false, ap: vec![], ai: vec![] }
    }

    /// Without the scaling of the rows and the check of the input.
    pub fn unscaled() -> Self {
        let solver = Klu::new();
        unsafe { kl_unscaled(solver.ctx) };
        solver
    }
}

impl Drop for Klu {
    fn drop(&mut self) {
        unsafe { if self.borrowed { kl_free_borrowed(self.ctx) } else { kl_free(self.ctx) } }
    }
}

impl LuSolver for Klu {
    fn load_pattern(&mut self, a: &Csc) {
        (self.ap, self.ai) = to_i32_indices(a);
    }
    fn analyze(&mut self, a: &Csc) {
        let status = unsafe {
            kl_analyze(self.ctx, a.n() as c_int, self.ap.as_mut_ptr(), self.ai.as_mut_ptr())
        };
        assert_eq!(status, 0, "klu analyze status {status}");
    }
    fn factor(&mut self, a: &Csc) {
        let status =
            unsafe { kl_factor(self.ctx, self.ap.as_mut_ptr(), self.ai.as_mut_ptr(), values(a)) };
        assert_eq!(status, 0, "klu factor status {status}");
    }
    fn refactor(&mut self, a: &Csc) {
        let status =
            unsafe { kl_refactor(self.ctx, self.ap.as_mut_ptr(), self.ai.as_mut_ptr(), values(a)) };
        assert_eq!(status, 0, "klu refactor status {status}");
    }
    fn lu_nnz(&self) -> usize {
        unsafe { kl_lu_nnz(self.ctx) as usize }
    }
    fn solve(&self, a: &Csc, b: &mut [f64], k: usize, transpose: bool) {
        let status = unsafe {
            kl_solve(self.ctx, transpose as c_int, a.n() as c_int, k as c_int, b.as_mut_ptr())
        };
        assert_eq!(status, 0, "klu solve status {status}");
    }
    fn per_thread(&self, a: &Csc) -> Option<Box<dyn LuSolver>> {
        let mut t = Klu {
            ctx: unsafe { kl_new() },
            borrowed: true,
            ap: self.ap.clone(),
            ai: self.ai.clone(),
        };
        let status = unsafe {
            kl_factor_shared(t.ctx, self.ctx, t.ap.as_mut_ptr(), t.ai.as_mut_ptr(), values(a))
        };
        assert_eq!(status, 0, "klu per-thread factor status {status}");
        Some(Box::new(t))
    }
}
