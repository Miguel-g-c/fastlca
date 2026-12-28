//! The products of a loop with the matrix, read where its entries are: no block is copied
//! out and no transpose is built.

use super::{NumberedLoop, SparseOperator};
use crate::matrix::Csc;

/// Numbers the loop whose rows are `component` (in supply-chain order): writes to
/// `block_row`, at each entry of its columns, the number of the entry's row in the loop,
/// or the loop's row count for a row of another block. `number_in_block` is `u32::MAX`
/// for every row on entry and on return: it holds the loop's numbers only while the loop
/// is numbered, so one array serves all the loops of a plan.
///
/// The positions are those of the whole matrix, cast to `u32`: `indexable` holds `a` to
/// fewer than `u32::MAX` entries.
pub(super) fn number_loop(
    a: &Csc,
    component: &[usize],
    number_in_block: &mut [u32],
    block_row: &mut [u32],
) -> NumberedLoop {
    let mut rows: Vec<u32> = component.iter().map(|&i| i as u32).collect();
    rows.sort_unstable();
    for (number, &i) in rows.iter().enumerate() {
        number_in_block[i as usize] = number as u32;
    }
    let outside = rows.len() as u32;
    let mut own_entries = 0;
    let entry_range = rows
        .iter()
        .map(|&j| {
            let (start, end) = (a.colptr[j as usize], a.colptr[j as usize + 1]);
            for (number, &i) in block_row[start..end].iter_mut().zip(&a.rowidx[start..end]) {
                *number = number_in_block[i].min(outside);
                own_entries += (*number != outside) as usize;
            }
            [start as u32, end as u32]
        })
        .collect();
    let supply_order = component.iter().map(|&i| number_in_block[i]).collect();
    for &i in &rows {
        number_in_block[i as usize] = u32::MAX;
    }
    NumberedLoop { rows, supply_order, entry_range, own_entries }
}

impl SparseOperator {
    /// The rows of the block (also its number of stored vectors).
    fn row_count(&self) -> usize {
        self.entry_range.len()
    }

    /// Ranges of stored vectors of about equal entries, one per task, for `threads`
    /// workers. The entries counted are all those of the block's columns, those outside
    /// the block included.
    pub(super) fn chunks(&self, threads: usize) -> Vec<(usize, usize)> {
        let n = self.row_count();
        // the entries before each stored vector
        let mut entries_before = Vec::with_capacity(n + 1);
        entries_before.push(0u32);
        for range in &self.entry_range {
            entries_before.push(entries_before[entries_before.len() - 1] + (range[1] - range[0]));
        }
        let nnz = entries_before[n] as usize;
        // below ~1 M non-zeros a product takes well under a millisecond: not worth a fork
        if threads <= 1 || nnz < 1_000_000 {
            return vec![(0, n)];
        }
        let parts = if self.gather { 4 * threads } else { threads };
        let mut out = Vec::with_capacity(parts);
        let mut lo = 0;
        for k in 1..=parts {
            let target = (nnz * k / parts) as u32;
            let hi = if k == parts {
                n
            } else {
                entries_before.partition_point(|&p| p < target).min(n).max(lo)
            };
            if hi > lo {
                out.push((lo, hi));
                lo = hi;
            }
        }
        out
    }

    /// y += op(A) x over stored vectors `first..end` in scatter form (op = A), with the
    /// values `vals` of the matrix; y has the element for rows outside the block. With
    /// `MAGNITUDE`, also `magnitude` += |op(A)| |x| in the same walk (each term |a x| is
    /// the |a| |x| of a product alone, to the bit); without, `magnitude` is not read.
    fn scatter_columns<const MAGNITUDE: bool>(
        &self,
        vals: &[f64],
        x: &[f64],
        y: &mut [f64],
        magnitude: &mut [f64],
        first: usize,
        end: usize,
    ) {
        let (entry_range, block_row) = (&self.entry_range[..], &self.block_row[..]);
        for j in first..end {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            let [start, stop] = entry_range[j].map(|p| p as usize);
            for (&i, &v) in block_row[start..stop].iter().zip(&vals[start..stop]) {
                let term = v * xj;
                y[i as usize] += term;
                if MAGNITUDE {
                    magnitude[i as usize] += term.abs();
                }
            }
        }
    }

    /// y = op(A) x for the stored vectors from `first` on, one per element of y, in gather
    /// form (op = Aᵀ), with the values `vals` of the matrix; x has the element for rows
    /// outside the block, with a zero in it. With `MAGNITUDE`, also `magnitude` =
    /// |op(A)| |x| in the same walk, one sum in the order of the entries; without,
    /// `magnitude` is not read.
    fn gather_rows<const MAGNITUDE: bool>(
        &self,
        vals: &[f64],
        x: &[f64],
        y: &mut [f64],
        magnitude: &mut [f64],
        first: usize,
    ) {
        let (entry_range, block_row) = (&self.entry_range[..], &self.block_row[..]);
        for (k, yi) in y.iter_mut().enumerate() {
            let [start, stop] = entry_range[first + k].map(|p| p as usize);
            let (rows, vals) = (&block_row[start..stop], &vals[start..stop]);
            let mut acc = [0f64; 4];
            let mut sum_of_magnitudes = 0f64;
            // four running sums; the row is cut out once, so only the positions in x are
            // checked entry by entry
            let (mut i4, mut v4) = (rows.chunks_exact(4), vals.chunks_exact(4));
            for (i, v) in (&mut i4).zip(&mut v4) {
                for u in 0..4 {
                    let term = v[u] * x[i[u] as usize];
                    acc[u] += term;
                    if MAGNITUDE {
                        sum_of_magnitudes += term.abs();
                    }
                }
            }
            for (&i, &v) in i4.remainder().iter().zip(v4.remainder()) {
                let term = v * x[i as usize];
                acc[0] += term;
                if MAGNITUDE {
                    sum_of_magnitudes += term.abs();
                }
            }
            *yi = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            if MAGNITUDE {
                magnitude[k] = sum_of_magnitudes;
            }
        }
    }

    /// y = op(A) x with the values `vals` of the matrix, and with `MAGNITUDE` also
    /// `magnitude` = |op(A)| |x| in the same walk over the entries; split over `chunks` on
    /// `pool`, or in one part on the calling thread without one (the caller gives a pool
    /// only for several chunks). `x`, `y` and (with `MAGNITUDE`) `magnitude` have one
    /// element more than the block has rows, for the entries outside it: `x` holds a zero
    /// there, and `y` and `magnitude` get one. Without `MAGNITUDE`, `magnitude` is not
    /// read (an empty slice will do).
    pub(super) fn apply<const MAGNITUDE: bool>(
        &self,
        vals: &[f64],
        x: &[f64],
        y: &mut [f64],
        magnitude: &mut [f64],
        chunks: &[(usize, usize)],
        pool: Option<crate::threads::Pool>,
    ) {
        let n = self.row_count();
        assert!(
            x.len() == n + 1
                && y.len() == n + 1
                && x[n] == 0.0
                && (!MAGNITUDE || magnitude.len() == n + 1)
        );
        use rayon::prelude::*;
        if !self.gather {
            y.iter_mut().for_each(|v| *v = 0.0);
            if MAGNITUDE {
                magnitude.iter_mut().for_each(|v| *v = 0.0);
            }
            let Some(pool) = pool else {
                self.scatter_columns::<MAGNITUDE>(vals, x, y, magnitude, 0, n);
                y[n] = 0.0;
                if MAGNITUDE {
                    magnitude[n] = 0.0;
                }
                return;
            };
            // each task scatters its columns into private vectors, then a parallel sum
            return pool.install(|| {
                // of one task: its part of `y`, and its part of `magnitude`
                type Parts = (Vec<f64>, Vec<f64>);
                let partial: Vec<Parts> = chunks
                    .par_iter()
                    .map(|&(first, end)| {
                        let mut t = vec![0f64; n + 1];
                        let mut tm = vec![0f64; if MAGNITUDE { n + 1 } else { 0 }];
                        self.scatter_columns::<MAGNITUDE>(vals, x, &mut t, &mut tm, first, end);
                        (t, tm)
                    })
                    .collect();
                let add = |out: &mut [f64], part: fn(&Parts) -> &Vec<f64>| {
                    out[..n].par_chunks_mut(4096).enumerate().for_each(|(b, ys)| {
                        let o = b * 4096;
                        for t in partial.iter().map(part) {
                            for (k, v) in ys.iter_mut().enumerate() {
                                *v += t[o + k];
                            }
                        }
                    })
                };
                add(y, |p| &p.0);
                if MAGNITUDE {
                    add(magnitude, |p| &p.1);
                }
            });
        }
        y[n] = 0.0;
        let y = &mut y[..n];
        let magnitude: &mut [f64] = if MAGNITUDE {
            magnitude[n] = 0.0;
            &mut magnitude[..n]
        } else {
            &mut []
        };
        let Some(pool) = pool else {
            return self.gather_rows::<MAGNITUDE>(vals, x, y, magnitude, 0);
        };
        let mut parts: Vec<(usize, &mut [f64], &mut [f64])> = Vec::with_capacity(chunks.len());
        let (mut rest, mut rest_magnitude) = (y, magnitude);
        let mut done = 0;
        for &(_, end) in chunks {
            let (head, tail) = rest.split_at_mut(end - done);
            let (head_magnitude, tail_magnitude) = if MAGNITUDE {
                rest_magnitude.split_at_mut(end - done)
            } else {
                (&mut [][..], &mut [][..])
            };
            parts.push((done, head, head_magnitude));
            (rest, rest_magnitude) = (tail, tail_magnitude);
            done = end;
        }
        pool.install(|| {
            parts
                .into_par_iter()
                .for_each(|(first, ys, ms)| self.gather_rows::<MAGNITUDE>(vals, x, ys, ms, first))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{SparseOperator, number_loop};
    use crate::matrix::Csc;
    use crate::threads::Threads;
    use std::sync::Arc;

    /// A matrix of `n` rows whose columns `block` (ascending) have about 30% of their
    /// entries in the block's rows, of both signs; with `outside`, as many again in the
    /// other rows. The other columns have entries in every row.
    fn with_a_block(n: usize, block: &[usize], outside: bool) -> Csc {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut t = Vec::new();
        for j in 0..n {
            let mine = block.contains(&j);
            for i in 0..n {
                let keep = if !mine {
                    next() % 4 == 0
                } else if block.contains(&i) {
                    next() % 10 < 3
                } else {
                    outside && next() % 10 < 3
                };
                if keep || i == j {
                    t.push((
                        i,
                        j,
                        (next() % 2001) as f64 / 1000.0 - 1.0 + if i == j { 3.0 } else { 0.0 },
                    ));
                }
            }
        }
        Csc::from_triplets(n, t)
    }

    /// The block of `a` on `block` as a matrix of its own, rows and columns numbered in
    /// that order.
    fn own_matrix(a: &Csc, block: &[usize]) -> Csc {
        let mut t = Vec::new();
        for (k, &j) in block.iter().enumerate() {
            for p in a.colptr[j]..a.colptr[j + 1] {
                if let Some(r) = block.iter().position(|&i| i == a.rowidx[p]) {
                    t.push((r, k, a.values[p]));
                }
            }
        }
        Csc::from_triplets(block.len(), t)
    }

    /// The operator of the columns `block` (ascending) of `a`, read in place.
    fn operator(a: &Csc, block: &[usize], gather: bool) -> SparseOperator {
        let mut block_row = vec![0u32; a.nnz()];
        let entry_range =
            number_loop(a, block, &mut vec![u32::MAX; a.n], &mut block_row).entry_range;
        SparseOperator { entry_range, block_row: Arc::new(block_row), gather }
    }

    /// The product of a block read in place among the columns of the whole matrix, against
    /// the same product on the block as a matrix of its own, with the same parts; and the
    /// product walked with |op(A)| |x|, against the product alone (the same bits): scatter
    /// (A), and both absolute products, give the same bits; gather (Aᵀ) adds an exact zero
    /// for each entry outside the block, which moves the later ones among its four running
    /// sums, so it agrees to rounding, |difference| ≤ 8 eps (|op(A)| |x|) per row. Without
    /// entries outside the block it gives the same bits too. In one part on the calling
    /// thread, and in three on a pool.
    #[test]
    fn a_block_read_in_place_multiplies_as_its_own_matrix() {
        let n = 120;
        // rows outside the block before, between and after its own
        let block: Vec<usize> = (10..40).chain(55..90).chain(100..110).collect();
        let m = block.len();
        let threads = Threads::new(3);
        for outside in [true, false] {
            let a = with_a_block(n, &block, outside);
            let own = own_matrix(&a, &block);
            let own_columns: Vec<usize> = (0..m).collect();
            let x: Vec<f64> = (0..=m)
                .map(|i| if i == m { 0.0 } else { ((i * 37) % 23) as f64 / 7.0 - 1.5 })
                .collect();
            for gather in [false, true] {
                let (in_place, alone) =
                    (operator(&a, &block, gather), operator(&own, &own_columns, gather));
                for (chunks, pool) in
                    [(vec![(0, m)], None), (vec![(0, 20), (20, 51), (51, m)], threads.pool())]
                {
                    // the product alone, and the product with |op(A)| |x| in the same walk
                    let run = |op: &SparseOperator, vals: &[f64]| {
                        let mut y = vec![f64::NAN; m + 1];
                        op.apply::<false>(vals, &x, &mut y, &mut [], &chunks, pool);
                        y
                    };
                    let run_with_magnitude = |op: &SparseOperator, vals: &[f64]| {
                        let (mut y, mut magnitude) = (vec![f64::NAN; m + 1], vec![f64::NAN; m + 1]);
                        op.apply::<true>(vals, &x, &mut y, &mut magnitude, &chunks, pool);
                        (y, magnitude)
                    };
                    let label =
                        format!("gather {gather}, outside {outside}, {} parts", chunks.len());
                    let same_bits = |p: &[f64], q: &[f64]| {
                        p.iter().zip(q).all(|(p, q)| p.to_bits() == q.to_bits())
                    };
                    let ((y_in_place, abs_in_place), (want_alone, abs_alone)) = (
                        run_with_magnitude(&in_place, &a.values),
                        run_with_magnitude(&alone, &own.values),
                    );
                    assert!(
                        same_bits(&abs_in_place[..m], &abs_alone[..m]) && abs_in_place[m] == 0.0,
                        "{label}: |op(A)| |x|"
                    );
                    let (y, want) = (run(&in_place, &a.values), run(&alone, &own.values));
                    assert!(
                        same_bits(&y, &y_in_place) && same_bits(&want, &want_alone),
                        "{label}: the product with |op(A)| |x| is the product alone"
                    );
                    assert_eq!(y[m], 0.0, "{label}");
                    if gather && outside {
                        let bound = |i: usize| 8.0 * f64::EPSILON * abs_alone[i];
                        assert!((0..m).all(|i| (y[i] - want[i]).abs() <= bound(i)), "{label}");
                    } else {
                        assert!(
                            y[..m].iter().zip(&want[..m]).all(|(p, q)| p.to_bits() == q.to_bits()),
                            "{label}"
                        );
                    }
                }
            }
        }
    }
}
