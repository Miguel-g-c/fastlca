//! The dense kernels of the BLAS and LAPACK that the build links, behind the float trait
//! `Real`: GEMM, TRSM and GETRF for f64 and f32, each checked against the sizes of its
//! arrays before the call.

use super::{BackupBuffers, KeptBuffer};
use std::os::raw::c_int;

const COL_MAJOR: c_int = 102;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;
const UPPER: c_int = 121;
const LOWER: c_int = 122;
const NON_UNIT: c_int = 131;
const UNIT: c_int = 132;
const LEFT: c_int = 141;
const RIGHT: c_int = 142;

#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe extern "C" {
    fn cblas_dgemm(
        o: c_int,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );
    fn cblas_sgemm(
        o: c_int,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
    fn cblas_dtrsm(
        o: c_int,
        side: c_int,
        uplo: c_int,
        ta: c_int,
        diag: c_int,
        m: c_int,
        n: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *mut f64,
        ldb: c_int,
    );
    fn cblas_strsm(
        o: c_int,
        side: c_int,
        uplo: c_int,
        ta: c_int,
        diag: c_int,
        m: c_int,
        n: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *mut f32,
        ldb: c_int,
    );
    fn dgetrf_(
        m: *const c_int,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        ipiv: *mut c_int,
        info: *mut c_int,
    );
    fn sgetrf_(
        m: *const c_int,
        n: *const c_int,
        a: *mut f32,
        lda: *const c_int,
        ipiv: *mut c_int,
        info: *mut c_int,
    );
}

/// The float types of the factors, f64 and f32, with the BLAS and LAPACK calls of the
/// dense kernels. (Their arguments keep the BLAS and LAPACK names: m, n, k, lda, ipiv.)
pub trait Real:
    Copy
    + Default
    + Send
    + Sync
    + PartialEq
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Add<Output = Self>
    + 'static
{
    /// `v` in this type (rounded to the nearest f32).
    fn from_f64(v: f64) -> Self;
    /// The value as an f64.
    fn to_f64(self) -> f64;
    /// C := alpha * op(A) * op(B) + beta * C   (column-major)
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &[Self],
        lda: usize,
        b: &[Self],
        ldb: usize,
        beta: f64,
        c: &mut [Self],
        ldc: usize,
    );
    /// B := op(A)⁻¹ B (`left`) or B op(A)⁻¹, op(A) = Aᵀ when `trans`, for A triangular
    /// (`upper` or lower, `unit` diagonal or not), column-major.
    #[allow(clippy::too_many_arguments)]
    fn trsm(
        left: bool,
        upper: bool,
        trans: bool,
        unit: bool,
        m: usize,
        n: usize,
        a: &[Self],
        lda: usize,
        b: &mut [Self],
        ldb: usize,
    );
    /// LU with partial pivoting of the leading k×k block (lda given). Returns info.
    fn getrf(k: usize, a: &mut [Self], lda: usize, ipiv: &mut [c_int]) -> i32;
    /// LU with partial pivoting of an m×n block.
    fn getrf_mn(m: usize, n: usize, a: &mut [Self], lda: usize, ipiv: &mut [c_int]) -> i32;
    /// The buffers of this float type an analysis keeps for the backup copy of a big
    /// front (see `FrontBackup`).
    #[doc(hidden)]
    fn kept_buffers(backups: &BackupBuffers) -> &std::sync::Mutex<Vec<KeptBuffer<Self>>>;
}

/// Panics unless a column-major array of `len` entries holds a `rows` × `cols` block with
/// leading dimension `ld`, and the sizes fit the integers of BLAS. Every call into BLAS
/// and LAPACK below goes through it first: the library reads and writes what the sizes
/// say, whatever the slices hold.
#[inline]
#[track_caller]
fn check_block(what: &str, len: usize, rows: usize, cols: usize, ld: usize) {
    let fits = ld <= c_int::MAX as usize && cols <= c_int::MAX as usize;
    let held = rows == 0 || cols == 0 || len >= ld * (cols - 1) + rows;
    assert!(
        ld >= rows.max(1) && fits && held,
        "{what}: a {rows} x {cols} block with leading dimension {ld} in an array of {len}"
    );
}

macro_rules! impl_real {
    ($t:ty, $gemm:ident, $trsm:ident, $getrf:ident, $kept:ident) => {
        // the calls into BLAS and LAPACK, each after `check_block`
        #[allow(unsafe_code)]
        impl Real for $t {
            #[inline]
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn gemm(
                ta: bool,
                tb: bool,
                m: usize,
                n: usize,
                k: usize,
                alpha: f64,
                a: &[Self],
                lda: usize,
                b: &[Self],
                ldb: usize,
                beta: f64,
                c: &mut [Self],
                ldc: usize,
            ) {
                if m == 0 || n == 0 || k == 0 {
                    return;
                }
                let (ar, ac) = if ta { (k, m) } else { (m, k) };
                let (br, bc) = if tb { (n, k) } else { (k, n) };
                check_block("gemm, A", a.len(), ar, ac, lda);
                check_block("gemm, B", b.len(), br, bc, ldb);
                check_block("gemm, C", c.len(), m, n, ldc);
                // SAFETY: the three arrays hold the blocks these sizes describe (checked above)
                unsafe {
                    $gemm(
                        COL_MAJOR,
                        if ta { TRANS } else { NO_TRANS },
                        if tb { TRANS } else { NO_TRANS },
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        alpha as $t,
                        a.as_ptr(),
                        lda as c_int,
                        b.as_ptr(),
                        ldb as c_int,
                        beta as $t,
                        c.as_mut_ptr(),
                        ldc as c_int,
                    )
                }
            }
            fn trsm(
                left: bool,
                upper: bool,
                trans: bool,
                unit: bool,
                m: usize,
                n: usize,
                a: &[Self],
                lda: usize,
                b: &mut [Self],
                ldb: usize,
            ) {
                if m == 0 || n == 0 {
                    return;
                }
                let order = if left { m } else { n };
                check_block("trsm, A", a.len(), order, order, lda);
                check_block("trsm, B", b.len(), m, n, ldb);
                // SAFETY: the two arrays hold the blocks these sizes describe (checked above)
                unsafe {
                    $trsm(
                        COL_MAJOR,
                        if left { LEFT } else { RIGHT },
                        if upper { UPPER } else { LOWER },
                        if trans { TRANS } else { NO_TRANS },
                        if unit { UNIT } else { NON_UNIT },
                        m as c_int,
                        n as c_int,
                        1.0,
                        a.as_ptr(),
                        lda as c_int,
                        b.as_mut_ptr(),
                        ldb as c_int,
                    )
                }
            }
            fn getrf_mn(m: usize, n: usize, a: &mut [Self], lda: usize, ipiv: &mut [c_int]) -> i32 {
                if m == 0 || n == 0 {
                    return 0;
                }
                check_block("getrf", a.len(), m, n, lda);
                assert!(
                    ipiv.len() >= m.min(n),
                    "getrf: {} pivots for a {m} x {n} block",
                    ipiv.len()
                );
                let (mm, nn, ld) = (m as c_int, n as c_int, lda as c_int);
                let mut info = 0;
                // SAFETY: `a` holds the m × n block and `ipiv` its min(m, n) pivots (checked above)
                unsafe { $getrf(&mm, &nn, a.as_mut_ptr(), &ld, ipiv.as_mut_ptr(), &mut info) };
                info
            }
            fn getrf(k: usize, a: &mut [Self], lda: usize, ipiv: &mut [c_int]) -> i32 {
                if k == 0 {
                    return 0;
                }
                check_block("getrf", a.len(), k, k, lda);
                assert!(ipiv.len() >= k, "getrf: {} pivots for a block of order {k}", ipiv.len());
                let (kk, ld) = (k as c_int, lda as c_int);
                let mut info = 0;
                // SAFETY: `a` holds the k × k block and `ipiv` its k pivots (checked above)
                unsafe { $getrf(&kk, &kk, a.as_mut_ptr(), &ld, ipiv.as_mut_ptr(), &mut info) };
                info
            }
            fn kept_buffers(backups: &BackupBuffers) -> &std::sync::Mutex<Vec<KeptBuffer<Self>>> {
                &backups.$kept
            }
        }
    };
}
impl_real!(f64, cblas_dgemm, cblas_dtrsm, dgetrf_, f64);
impl_real!(f32, cblas_sgemm, cblas_strsm, sgetrf_, f32);

#[cfg(test)]
mod tests {
    use super::Real;

    // BLAS and LAPACK read and write what the sizes say. The wrappers must refuse sizes
    // that their arrays do not hold, and still compute when they do.

    #[test]
    #[should_panic(expected = "gemm, A")]
    fn gemm_refuses_a_block_larger_than_its_array() {
        let (a, b, mut c) = ([1.0f64; 3], [1.0f64; 4], [0.0f64; 4]);
        f64::gemm(false, false, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut c, 2);
    }

    #[test]
    #[should_panic(expected = "gemm, C")]
    fn gemm_refuses_a_leading_dimension_below_the_rows() {
        let (a, b, mut c) = ([1.0f32; 4], [1.0f32; 4], [0.0f32; 4]);
        f32::gemm(false, false, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut c, 1);
    }

    #[test]
    #[should_panic(expected = "trsm, B")]
    fn trsm_refuses_a_block_larger_than_its_array() {
        let (a, mut b) = ([1.0f32; 4], [1.0f32; 3]);
        f32::trsm(true, false, false, true, 2, 2, &a, 2, &mut b, 2);
    }

    #[test]
    #[should_panic(expected = "getrf")]
    fn getrf_refuses_a_block_larger_than_its_array() {
        let (mut a, mut ipiv) = ([1.0f64; 3], [0; 2]);
        f64::getrf(2, &mut a, 2, &mut ipiv);
    }

    #[test]
    #[should_panic(expected = "pivots")]
    fn getrf_refuses_too_few_pivots() {
        let (mut a, mut ipiv) = ([1.0f64; 6], [0; 1]);
        f64::getrf_mn(3, 2, &mut a, 3, &mut ipiv);
    }

    #[test]
    fn the_wrappers_compute_on_blocks_inside_larger_arrays() {
        // A = [1 2; 3 4] and B = [5 6; 7 8] by columns, with a leading dimension of 3
        let a = [1.0f64, 3.0, 0.0, 2.0, 4.0];
        let b = [5.0f64, 7.0, 0.0, 6.0, 8.0];
        let mut c = [0.0f64; 5];
        f64::gemm(false, false, 2, 2, 2, 1.0, &a, 3, &b, 3, 0.0, &mut c, 3);
        assert_eq!(c, [19.0, 43.0, 0.0, 22.0, 50.0]);
        // L = [1 0; 3 1] (unit lower triangle of A): L X = B
        let mut x = b;
        f64::trsm(true, false, false, true, 2, 2, &a, 3, &mut x, 3);
        assert_eq!(x, [5.0, -8.0, 0.0, 6.0, -10.0]);
        // LU of A with the larger entry of the first column on top
        let (mut lu, mut ipiv) = (a, [0; 2]);
        assert_eq!(f64::getrf_mn(2, 2, &mut lu, 3, &mut ipiv), 0);
        assert_eq!(ipiv, [2, 2]);
        assert!(
            (lu[0] - 3.0).abs() < 1e-15
                && (lu[1] - 1.0 / 3.0).abs() < 1e-15
                && (lu[4] - (2.0 - 4.0 / 3.0)).abs() < 1e-15,
            "{lu:?}"
        );
    }
}
