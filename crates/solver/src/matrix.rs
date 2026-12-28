//! Compressed sparse column storage, and its import and export as Matrix Market files.

use crate::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

/// Square sparse matrix in compressed columns: the entries of column j are at positions
/// `colptr[j]..colptr[j + 1]` of `rowidx` and `values`. A row appears once in a column;
/// the rows of a column need not be sorted.
///
/// Every `Csc` is a valid matrix: [`Csc::new`] checks the arrays it is given, and the
/// other ways to make one (`from_triplets`, `transpose`, `read_matrix_market`) give valid
/// ones too. The arrays can be read but not changed, except the values
/// ([`Csc::values_mut`]), which do not affect validity.
#[derive(Clone)]
pub struct Csc {
    pub(crate) n: usize,
    pub(crate) colptr: Vec<usize>,
    pub(crate) rowidx: Vec<usize>,
    pub(crate) values: Vec<f64>,
}

/// The size and the number of entries; the arrays would fill the screen.
impl std::fmt::Debug for Csc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Csc").field("n", &self.n).field("nnz", &self.nnz()).finish_non_exhaustive()
    }
}

/// A matrix in compressed columns that borrows its three arrays: what the solver works
/// on, since the pattern is kept by the analysis and the values by the factorization.
#[derive(Clone, Copy)]
pub(crate) struct CscRef<'a> {
    pub(crate) n: usize,
    pub(crate) colptr: &'a [usize],
    pub(crate) rowidx: &'a [usize],
    pub(crate) values: &'a [f64],
}

impl CscRef<'_> {
    pub(crate) fn nnz(&self) -> usize {
        self.rowidx.len()
    }

    /// See `Csc::componentwise_backward_error`.
    pub(crate) fn componentwise_backward_error(
        &self,
        x: &[f64],
        b: &[f64],
        r: &mut [f64],
        transpose: bool,
    ) -> f64 {
        self.componentwise_backward_error_floored(x, b, r, transpose, None)
    }

    /// The largest |entry| of each row of op(A).
    pub(crate) fn row_scale(&self, transpose: bool) -> Vec<f64> {
        let mut scale = vec![0f64; self.n];
        for j in 0..self.n {
            for p in self.colptr[j]..self.colptr[j + 1] {
                let row = if transpose { j } else { self.rowidx[p] };
                scale[row] = scale[row].max(self.values[p].abs());
            }
        }
        scale
    }

    /// `componentwise_backward_error`, or with `floor`, a test that measures row i against at least
    /// `floor[i]` · ‖x‖∞ instead of its own terms when those are smaller: for a solve with
    /// partial pivoting, which leaves rounding noise in rows where the exact answer is
    /// zero.
    pub(crate) fn componentwise_backward_error_floored(
        &self,
        x: &[f64],
        b: &[f64],
        r: &mut [f64],
        transpose: bool,
        floor: Option<&[f64]>,
    ) -> f64 {
        let n = self.n;
        let mut den: Vec<f64> = b.iter().map(|v| v.abs()).collect();
        r[..n].iter_mut().for_each(|v| *v = 0.0);
        if transpose {
            for j in 0..n {
                let (mut s, mut d) = (0f64, 0f64);
                for p in self.colptr[j]..self.colptr[j + 1] {
                    let t = self.values[p] * x[self.rowidx[p]];
                    s += t;
                    d += t.abs();
                }
                r[j] = s;
                den[j] += d;
            }
        } else {
            for j in 0..n {
                let xj = x[j];
                if xj == 0.0 {
                    continue; // supply vectors are sparse
                }
                for p in self.colptr[j]..self.colptr[j + 1] {
                    let t = self.values[p] * xj;
                    r[self.rowidx[p]] += t;
                    den[self.rowidx[p]] += t.abs();
                }
            }
        }
        let x_norm = x.iter().fold(0f64, |s, v| s.max(v.abs()));
        if !x_norm.is_finite() {
            return f64::INFINITY;
        }
        let mut err = 0f64;
        for i in 0..n {
            r[i] = b[i] - r[i];
            if !r[i].is_finite() {
                return f64::INFINITY;
            }
            if r[i] != 0.0 && den[i] > BACKWARD_ERROR_UNDERFLOW {
                let den = floor.map_or(den[i], |floor| den[i].max(floor[i] * x_norm));
                err = err.max(r[i].abs() / den);
            }
        }
        err
    }

    /// The componentwise backward error (`Csc::componentwise_backward_error`) of each of the
    /// k columns of X (column-major n × k) for op(A) X = B, in one pass over the matrix.
    pub(crate) fn componentwise_backward_errors(
        &self,
        x: &[f64],
        b: &[f64],
        k: usize,
        transpose: bool,
    ) -> Vec<f64> {
        self.componentwise_backward_errors_with_residual(x, b, k, transpose, None)
    }

    /// `componentwise_backward_errors`, also writing the residuals B − op(A) X (column-major) to `residuals`.
    pub(crate) fn componentwise_backward_errors_with_residual(
        &self,
        x: &[f64],
        b: &[f64],
        k: usize,
        transpose: bool,
        mut residuals: Option<&mut [f64]>,
    ) -> Vec<f64> {
        let n = self.n;
        // row-major copies: the k values of a row are contiguous
        let mut x_by_rows = vec![0f64; n * k];
        for c in 0..k {
            for i in 0..n {
                x_by_rows[i * k + c] = x[c * n + i];
            }
        }
        let mut r = vec![0f64; n * k];
        let mut den = vec![0f64; n * k];
        for j in 0..n {
            if transpose {
                let (rj, dj) = (&mut r[j * k..(j + 1) * k], &mut den[j * k..(j + 1) * k]);
                for p in self.colptr[j]..self.colptr[j + 1] {
                    let (i, v) = (self.rowidx[p], self.values[p]);
                    for ((rv, dv), &xv) in
                        rj.iter_mut().zip(dj.iter_mut()).zip(&x_by_rows[i * k..(i + 1) * k])
                    {
                        let t = v * xv;
                        *rv += t;
                        *dv += t.abs();
                    }
                }
            } else {
                let xj = &x_by_rows[j * k..(j + 1) * k];
                if xj.iter().all(|&v| v == 0.0) {
                    continue; // supply vectors are sparse
                }
                for p in self.colptr[j]..self.colptr[j + 1] {
                    let (i, v) = (self.rowidx[p], self.values[p]);
                    for ((rv, dv), &xv) in r[i * k..(i + 1) * k]
                        .iter_mut()
                        .zip(den[i * k..(i + 1) * k].iter_mut())
                        .zip(xj)
                    {
                        let t = v * xv;
                        *rv += t;
                        *dv += t.abs();
                    }
                }
            }
        }
        let mut err = vec![0f64; k];
        for i in 0..n {
            for c in 0..k {
                let bv = b[c * n + i];
                let rv = bv - r[i * k + c];
                if let Some(out) = residuals.as_deref_mut() {
                    out[c * n + i] = rv;
                }
                if !rv.is_finite() || !x_by_rows[i * k + c].is_finite() {
                    err[c] = f64::INFINITY;
                } else if rv != 0.0 && den[i * k + c] + bv.abs() > BACKWARD_ERROR_UNDERFLOW {
                    err[c] = err[c].max(rv.abs() / (den[i * k + c] + bv.abs()));
                }
            }
        }
        err
    }
}

/// An equation whose terms are all below this is left out of the componentwise backward
/// error: within 28 decades of the smallest f64, products of its terms lose digits to
/// underflow, and a relative accuracy means nothing there.
pub(crate) const BACKWARD_ERROR_UNDERFLOW: f64 = 1e-280;

/// The power of two that brings a right-hand side to about 1 when it is divided by it (1 for
/// a zero one). It rounds nothing, and then a demand of 1e-300 or 1e+300 is solved, and its
/// error measured, like one of 1: as it is, the first is below `BACKWARD_ERROR_UNDERFLOW` in
/// every row, where x = 0 has no error, and both are outside the range of f32.
///
/// It is the power of a normal number. `powi` gives 0 below 2⁻¹⁰²²: subnormal numbers are
/// divided by that and are at most 1. And the logarithm of the largest f64 rounds up to 1024,
/// where the power is infinite.
pub(crate) fn power_of_two_scale(b: &[f64]) -> f64 {
    let top = b.iter().fold(0f64, |a, v| a.max(v.abs()));
    if top > 0.0 {
        let exponent = top.log2().floor() as i32;
        2f64.powi(exponent.clamp(f64::MIN_EXP - 1, f64::MAX_EXP - 1))
    } else {
        1.0
    }
}

/// The componentwise backward error ([`Csc::componentwise_backward_error`]) a refined
/// solve of the factorization aims at (or the check tolerance, when lower), and the one
/// GMRES must reach for its answer to be accepted (or the tolerance asked, when higher).
/// About 1000 times the unit roundoff u = 1.1e-16: the residual itself is computed with a
/// rounding of up to about p · u of a row's terms (p the entries of the row), in practice
/// far less, and GMRES reaches 1e-13 on the loops of real LCA matrices (not on every
/// Monte Carlo draw far from the mean values). To first order it bounds the error of x
/// relative to its largest component by Skeel's condition number times 1e-13.
pub(crate) const BACKWARD_ERROR_TARGET: f64 = 1e-13;
/// Componentwise backward error accepted when an iteration stops improving; above it the
/// solve has failed and the caller must fall back (factorize, pivot, or report an error).
pub(crate) const BACKWARD_ERROR_ACCEPTED: f64 = 1e-9;

/// Whether every value is finite. The scan does not stop at the first one that is not,
/// so that it vectorizes: on values that are all finite, the usual case, that is faster
/// than a scan that could stop. Every scan of the crate for NaN and infinity alone is
/// this one; where the position is reported, it is looked for only after this said no.
pub(crate) fn all_finite(v: &[f64]) -> bool {
    v.iter().fold(true, |ok, v| ok & v.is_finite())
}

impl Csc {
    /// The n × n matrix with these arrays: n + 1 column pointers that start at 0, never
    /// decrease and end at the number of entries, the row of each entry in `rowidx`, and
    /// its value in `values`. The rows of a column need not be sorted.
    ///
    /// The arrays are checked and kept as they are, without a copy. What is wrong with
    /// them is an [`Error::Malformed`]: a count that does not match, a row of n or more,
    /// or a row twice in a column. A repeated entry is refused because the factorization
    /// does not add the two values up: sum them before ([`Csc::from_triplets`] does).
    ///
    /// ```
    /// use fastlca_solver::{Csc, Error};
    ///
    /// # fn main() -> Result<(), Error> {
    /// // A = [ 4.0  0.0 ]
    /// //     [-1.0  2.0 ]: column 0 holds rows 0 and 1, column 1 holds row 1
    /// let a = Csc::new(2, vec![0, 2, 3], vec![0, 1, 1], vec![4.0, -1.0, 2.0])?;
    /// assert_eq!((a.n(), a.nnz()), (2, 3));
    ///
    /// // row 1 twice in column 0
    /// let twice = Csc::new(2, vec![0, 2, 3], vec![1, 1, 1], vec![4.0, -1.0, 2.0]);
    /// assert!(matches!(twice, Err(Error::Malformed(_))));
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(
        n: usize,
        colptr: Vec<usize>,
        rowidx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Csc, Error> {
        let a = Csc { n, colptr, rowidx, values };
        a.validate()?;
        Ok(a)
    }

    /// The number of rows, which is the number of columns.
    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }

    /// The n + 1 column pointers: the entries of column j are at positions
    /// `colptr()[j]..colptr()[j + 1]` of `rowidx()` and `values()`.
    #[inline]
    pub fn colptr(&self) -> &[usize] {
        &self.colptr
    }

    /// The row of each entry, column after column.
    #[inline]
    pub fn rowidx(&self) -> &[usize] {
        &self.rowidx
    }

    /// The value of each entry, in the order of `rowidx()`.
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The values, to change in place. Any value keeps the matrix valid: a NaN or an
    /// infinity is an error when the matrix is factorized.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// The check of [`Csc::new`].
    fn validate(&self) -> Result<(), Error> {
        let n = self.n;
        let bad = |what: String| Err(Error::Malformed(format!("malformed matrix: {what}")));
        // (n + 1 does not exist for the largest usize: no array goes with that size)
        if n.checked_add(1) != Some(self.colptr.len()) {
            return bad(format!(
                "{} column pointers for {n} columns (it takes one more than columns)",
                self.colptr.len()
            ));
        }
        if self.colptr[0] != 0 {
            return bad(format!("the column pointers start at {}, not at 0", self.colptr[0]));
        }
        if let Some(j) = (0..n).find(|&j| self.colptr[j] > self.colptr[j + 1]) {
            return bad(format!("the column pointers decrease after column {j}"));
        }
        if self.colptr[n] != self.rowidx.len() {
            return bad(format!(
                "the column pointers end at {} and there are {} row indices",
                self.colptr[n],
                self.rowidx.len()
            ));
        }
        if self.values.len() != self.rowidx.len() {
            return bad(format!(
                "{} row indices and {} values",
                self.rowidx.len(),
                self.values.len()
            ));
        }
        // seen[i]: the last column that held row i (made for the first unsorted column)
        let mut seen: Vec<usize> = Vec::new();
        for j in 0..n {
            let rows = &self.rowidx[self.colptr[j]..self.colptr[j + 1]];
            let mut increasing = true;
            for (k, &i) in rows.iter().enumerate() {
                if i >= n {
                    return bad(format!("row {i} in column {j} of a matrix of {n} rows"));
                }
                increasing &= k == 0 || rows[k - 1] < i;
            }
            if increasing {
                continue; // a sorted column: no row twice
            }
            if seen.is_empty() {
                seen = vec![usize::MAX; n];
            }
            for &i in rows {
                if seen[i] == j {
                    return bad(format!(
                        "row {i} twice in column {j} (sum repeated entries first)"
                    ));
                }
                seen[i] = j;
            }
        }
        Ok(())
    }

    /// The number of entries.
    pub fn nnz(&self) -> usize {
        self.rowidx.len()
    }

    /// Builds a CSC matrix from (row, col, value) triplets, summing duplicates.
    ///
    /// # Panics
    ///
    /// If a row or a column is n or more; the message says which.
    pub fn from_triplets(n: usize, mut triplets: Vec<(usize, usize, f64)>) -> Self {
        for &(i, j, _) in &triplets {
            assert!(i < n, "from_triplets: row {i} in column {j} of a matrix of {n} rows");
            assert!(j < n, "from_triplets: column {j} of a matrix of {n} columns");
        }
        triplets.sort_unstable_by_key(|&(i, j, _)| (j, i));
        let mut colptr = vec![0usize; n + 1];
        let mut rowidx = Vec::with_capacity(triplets.len());
        let mut vals: Vec<f64> = Vec::with_capacity(triplets.len());
        let mut last: Option<(usize, usize)> = None;
        for (i, j, v) in triplets {
            if last == Some((i, j)) {
                *vals.last_mut().unwrap() += v;
                continue;
            }
            last = Some((i, j));
            rowidx.push(i);
            vals.push(v);
            colptr[j + 1] += 1;
        }
        for j in 0..n {
            colptr[j + 1] += colptr[j];
        }
        Csc { n, colptr, rowidx, values: vals }
    }

    /// The transpose Aᵀ, with the rows of each column in order.
    pub fn transpose(&self) -> Self {
        let n = self.n;
        let mut cnt = vec![0usize; n + 1];
        for &i in &self.rowidx {
            cnt[i + 1] += 1;
        }
        for i in 0..n {
            cnt[i + 1] += cnt[i];
        }
        let colptr = cnt.clone();
        let mut next = cnt;
        let mut rowidx = vec![0usize; self.nnz()];
        let mut vals = vec![0f64; self.nnz()];
        for j in 0..n {
            for p in self.colptr[j]..self.colptr[j + 1] {
                let i = self.rowidx[p];
                let q = next[i];
                next[i] += 1;
                rowidx[q] = j;
                vals[q] = self.values[p];
            }
        }
        Csc { n, colptr, rowidx, values: vals }
    }

    /// y = A x
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        y.iter_mut().for_each(|v| *v = 0.0);
        for j in 0..self.n {
            let xj = x[j];
            for p in self.colptr[j]..self.colptr[j + 1] {
                y[self.rowidx[p]] += self.values[p] * xj;
            }
        }
    }

    /// y = Aᵀ x
    pub fn matvec_transposed(&self, x: &[f64], y: &mut [f64]) {
        for j in 0..self.n {
            let mut s = 0.0;
            for p in self.colptr[j]..self.colptr[j + 1] {
                s += self.values[p] * x[self.rowidx[p]];
            }
            y[j] = s;
        }
    }

    /// The componentwise backward error of x for op(A) x = b, with r = b − op(A) x written
    /// to `residual`:
    ///
    /// ω = max_i |r_i| / (|op(A)| |x| + |b|)_i,
    ///
    /// the smallest ε such that x solves exactly a system whose every entry of A and of b
    /// is moved by at most ε of itself (Oettli and Prager 1964). It is the backward error
    /// LAPACK's refinement reports (BERR of xGERFS) and SuperLU's. Every row is measured
    /// against its own terms, so the value does not change when a product or a process is
    /// measured in another unit (rows and columns of A scaled). That matters on LCA
    /// matrices, whose units make the answer of one loop span many decades: a
    /// normwise test, or a floor relative to ‖x‖∞, passes residuals far larger than the
    /// terms of the rows of small x.
    ///
    /// A row whose terms |op(A)| |x| + |b| are all below 1e-280 is left out: there the
    /// products of its terms lose digits to underflow. LAPACK guards such rows another way:
    /// when the denominator is at most SAFE1 / u (u = 2⁻⁵³, LAPACK's EPS), it adds SAFE1 =
    /// (n + 1) · (smallest normal number) to the numerator and the denominator. A row whose
    /// residual is exactly zero counts as zero. x or a residual
    /// that is not finite gives infinity.
    ///
    /// What it says of x: to first order, the largest error of x relative to the largest
    /// |x| is at most ω times Skeel's condition number ‖ |op(A)⁻¹| (|op(A)| |x| + |b|) ‖∞ /
    /// ‖x‖∞, which is small on LCA matrices. A component far below the largest can still be
    /// wrong in relative terms, as with any backward-stable solver.
    pub fn componentwise_backward_error(
        &self,
        x: &[f64],
        b: &[f64],
        residual: &mut [f64],
        transpose: bool,
    ) -> f64 {
        self.view().componentwise_backward_error(x, b, residual, transpose)
    }

    /// The matrix as borrowed slices.
    pub(crate) fn view(&self) -> CscRef<'_> {
        CscRef { n: self.n, colptr: &self.colptr, rowidx: &self.rowidx, values: &self.values }
    }

    /// Matrix Market import (coordinate, real/integer, general or symmetric). Duplicates
    /// are summed. A file that is not such a matrix (empty, no or a malformed size line,
    /// not square, not coordinate, complex, skew-symmetric or Hermitian, a bad number, an
    /// index of 0 or above n, another number of entries than the size line says) is an error
    /// of kind `InvalidData` that names the line.
    pub fn read_matrix_market(path: &Path) -> std::io::Result<Self> {
        use std::io::BufRead;
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let bad = |line: usize, what: String| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{}, line {line}: {what}", path.display()),
            )
        };
        let mut lines = BufReader::new(file).lines().enumerate().map(|(k, l)| (k + 1, l));
        let mut header = String::new();
        // the size line: rows, columns, entries
        let (n, declared) = loop {
            let Some((k, l)) = lines.next() else {
                return Err(bad(0, "no size line (rows, columns, entries)".into()));
            };
            let l = l?;
            if l.starts_with("%%") {
                header = l.to_lowercase();
                continue;
            }
            if l.starts_with('%') || l.trim().is_empty() {
                continue;
            }
            let v: Vec<usize> = l
                .split_whitespace()
                .map(|x| x.parse())
                .collect::<Result<_, _>>()
                .map_err(|_| bad(k, format!("not a size line: {l:?}")))?;
            let [rows, cols, entries] = v[..] else {
                return Err(bad(k, format!("not a size line (rows, columns, entries): {l:?}")));
            };
            if rows != cols {
                return Err(bad(
                    k,
                    format!("a technology matrix is square, this one is {rows} × {cols}"),
                ));
            }
            break (rows, entries);
        };
        if !header.contains("coordinate") {
            return Err(bad(1, "only coordinate Matrix Market files are supported".into()));
        }
        // (read as another kind, these would be another matrix)
        if let Some(kind) = ["complex", "skew-symmetric", "hermitian"]
            .into_iter()
            .find(|&kind| header.split_whitespace().any(|word| word == kind))
        {
            return Err(bad(1, format!("{kind} Matrix Market files are not supported")));
        }
        let symmetric = header.contains("symmetric");
        // (an entry line has 4 bytes at least: the declared count is not trusted beyond that)
        let mut triplets = Vec::with_capacity(declared.min(len as usize / 4));
        let index = |k: usize, x: Option<&str>, what: &str| -> std::io::Result<usize> {
            let x = x.ok_or_else(|| bad(k, format!("no {what}")))?;
            match x.parse::<usize>() {
                Ok(i) if (1..=n).contains(&i) => Ok(i - 1),
                Ok(i) => Err(bad(k, format!("{what} {i} of a matrix of {n} (indices start at 1)"))),
                Err(_) => Err(bad(k, format!("{what} not a number: {x:?}"))),
            }
        };
        let (mut entries, mut last_line) = (0usize, 0);
        for (k, l) in lines {
            let l = l?;
            last_line = k;
            if l.starts_with('%') || l.trim().is_empty() {
                continue;
            }
            entries += 1;
            let mut it = l.split_whitespace();
            let i = index(k, it.next(), "row")?;
            let j = index(k, it.next(), "column")?;
            let v: f64 = match it.next() {
                Some(x) => x.parse().map_err(|_| bad(k, format!("value not a number: {x:?}")))?,
                None => 1.0,
            };
            triplets.push((i, j, v));
            if symmetric && i != j {
                triplets.push((j, i, v));
            }
        }
        // (fewer: the file was cut off)
        if entries != declared {
            let what =
                format!("the file ends after {entries} entries, its size line says {declared}");
            return Err(bad(last_line, what));
        }
        Ok(Csc::from_triplets(n, triplets))
    }

    /// Matrix Market export, for reading the matrix with other tools.
    pub fn write_matrix_market(&self, path: &Path) -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(w, "%%MatrixMarket matrix coordinate real general")?;
        writeln!(w, "{} {} {}", self.n, self.n, self.nnz())?;
        for j in 0..self.n {
            for p in self.colptr[j]..self.colptr[j + 1] {
                writeln!(w, "{} {} {:.17e}", self.rowidx[p] + 1, j + 1, self.values[p])?;
            }
        }
        // (dropped with the rest unwritten, it would hide the error of a full disk)
        w.flush()
    }
}
