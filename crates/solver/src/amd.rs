//! Approximate minimum degree ordering: AMD of SuiteSparse (version 3.3.4), ported to Rust.
//!
//! The order in which the rows and columns of a sparse matrix are eliminated decides how
//! many zeros fill in. AMD picks, at every step, a row with the fewest links left in the
//! graph of A + Aᵀ, where the count is a cheap upper bound brought up to date after each
//! elimination (P. Amestoy, T. Davis, I. Duff, "An approximate minimum degree ordering
//! algorithm", SIAM J. Matrix Anal. Appl. 17(4), 1996).
//!
//! This is a port of `amd_order` and what it calls
//! (`AMD/Source/amd_{order,valid,preprocess,aat,1,2,postorder,post_tree}.c`), with the
//! names of the original. For the same pattern and controls it returns the same
//! permutation as the original. That rests on details that look arbitrary: the order of
//! the entries in each list of the graph, the hash of a supervariable and every tie
//! between rows of equal degree. Change one and the result is still a good order, but
//! another one.
//!
//! It follows the original statement for statement, except in two inner loops of `amd_2`
//! (scan 1, and the variables of scan 2), which compute the same values without a branch:
//! on technology matrices those branches are mispredicted often enough to take a visible
//! part of the ordering time.
//!
//! Every array index is checked (see `Ints`) and the module has no `unsafe`. The C checks
//! nothing. With its checks the port takes about the time of the C.
//!
//! Left out: the statistics of `Info` and the debugging code. Integers are 32-bit, as in
//! `amd_order` (not `amd_l_order`).

// The original is distributed under these terms, which cover this port:
//
// AMD, Copyright (c), 1996-2022, Timothy A. Davis,
// Patrick R. Amestoy, and Iain S. Duff.  All Rights Reserved.
//
// Availability:
//
//     http://www.suitesparse.com
//
// -------------------------------------------------------------------------------
// AMD License: BSD 3-clause:
// -------------------------------------------------------------------------------
//
//     Redistribution and use in source and binary forms, with or without
//     modification, are permitted provided that the following conditions are met:
//         * Redistributions of source code must retain the above copyright
//           notice, this list of conditions and the following disclaimer.
//         * Redistributions in binary form must reproduce the above copyright
//           notice, this list of conditions and the following disclaimer in the
//           documentation and/or other materials provided with the distribution.
//         * Neither the name of the organizations to which the authors are
//           affiliated, nor the names of its contributors may be used to endorse
//           or promote products derived from this software without specific prior
//           written permission.
//
//     THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
//     AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//     IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
//     ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
//     DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
//     (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//     SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//     CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
//     LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
//     OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
//     DAMAGE.

#![forbid(unsafe_code)]

mod eliminate;
mod graph;
mod postorder;

use eliminate::amd_2;
use graph::{aat, amd_1, preprocess, valid};
use std::ops::{Index, IndexMut};

/// The integer of the original (`Int` of `amd_order`).
type Int = i32;

const EMPTY: Int = -1;

/// Marks an index as something else, in place: `flip(flip(i)) == i`, `flip(EMPTY) == EMPTY`,
/// and the flip of an index is below `EMPTY`.
#[inline(always)]
fn flip(i: Int) -> Int {
    -i - 2
}

/// A work array indexed as in the original, with a signed 32-bit integer.
///
/// Every index is checked, in every build: an index outside the array (a negative one
/// included, since it becomes a huge `usize`) is a panic, never a read or a write outside
/// it. The algorithm keeps its indices in bounds by itself, as the C relies on: `valid`
/// rejects a pattern with a row outside 0..n, and from then on every value read from these
/// arrays as an index was written by this module as a row (below n) or as a position of
/// `iw` (below its length). The checks are there in case the port has a mistake that no
/// test has met. They cost a noticeable part of the ordering time, but the ordering runs
/// once per sparsity pattern.
struct Ints<'a>(&'a mut [Int]);

impl Index<Int> for Ints<'_> {
    type Output = Int;
    #[inline(always)]
    fn index(&self, i: Int) -> &Int {
        &self.0[i as usize]
    }
}

impl IndexMut<Int> for Ints<'_> {
    #[inline(always)]
    fn index_mut(&mut self, i: Int) -> &mut Int {
        &mut self.0[i as usize]
    }
}

/// Elimination order of an n × n pattern given in compressed columns, by AMD on A + Aᵀ:
/// position k of the result is the row and column eliminated k-th.
///
/// `dense` and `aggressive` are the two controls of AMD. A row with more than
/// max(16, `dense` · √n) links is set aside and ordered last; a negative `dense` sets aside
/// only a row linked to every other one. `aggressive` absorbs an element whose rows are all
/// in the one being formed, which costs little and gives a slightly better order.
///
/// A column may be unsorted or hold a row twice. An error if the pattern is not one
/// (pointers that do not start at 0 or decrease, a row ≥ n) or is too large for AMD's
/// 32-bit integers.
pub fn order(
    n: usize,
    colptr: &[usize],
    rowidx: &[usize],
    dense: f64,
    aggressive: bool,
) -> Result<Vec<usize>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let jumbled = valid(n, colptr, rowidx)?;
    let nz = colptr[n];
    fits(n, nz)?;

    // a jumbled pattern is replaced by its transpose, which comes out sorted and without
    // repeats: A + Aᵀ is the same
    let (rp, ri);
    let (cp, ci) = if jumbled {
        (rp, ri) = preprocess(n, colptr, rowidx);
        (&rp[..], &ri[..])
    } else {
        (colptr, rowidx)
    };

    // the six arrays of size n and the lists of the graph, `S` of the original
    let mut len = vec![0 as Int; n];
    let mut last = vec![0 as Int; n];
    let nzaat = aat(n, cp, ci, &mut len, &mut last);
    // room for the lists, a fifth more as elbow room, and n, as the original. The lists
    // are compacted when it runs out; that moves them and changes no decision.
    let iwlen = nzaat + nzaat / 5 + n;
    fits_workspace(n, iwlen)?;
    let mut pe = vec![0 as Int; n];
    let mut nv = vec![0 as Int; n];
    let mut head = vec![0 as Int; n];
    let mut elen = vec![0 as Int; n];
    let mut degree = vec![0 as Int; n];
    let mut w = vec![0 as Int; n];
    let mut iw = vec![0 as Int; iwlen];
    let mut next = vec![0 as Int; n];

    let pfree = amd_1(n, cp, ci, &len, &mut pe, &mut nv, &mut w, &mut iw);
    amd_2(
        n as Int,
        Ints(&mut pe),
        Ints(&mut iw),
        Ints(&mut len),
        iwlen as Int,
        pfree as Int,
        Ints(&mut nv),
        Ints(&mut next),
        Ints(&mut last),
        Ints(&mut head),
        Ints(&mut elen),
        Ints(&mut degree),
        Ints(&mut w),
        dense,
        aggressive,
    );
    Ok(last.into_iter().map(|i| i as usize).collect())
}

/// Whether n rows and nz entries leave room for the work of AMD in 32-bit integers (the
/// check of `amd_order`).
fn fits(n: usize, nz: usize) -> Result<(), String> {
    let too_large = Int::MAX as usize / std::mem::size_of::<Int>();
    if n < too_large && nz < too_large {
        Ok(())
    } else {
        Err(format!(
            "matrix too large: a block of {n} rows and {nz} entries is beyond the 32-bit integers of the ordering (AMD)"
        ))
    }
}

/// Whether the lists of the graph (`iwlen` integers) and the six arrays of n fit in AMD's
/// 32-bit integers.
fn fits_workspace(n: usize, iwlen: usize) -> Result<(), String> {
    if iwlen.saturating_add(6 * n) < Int::MAX as usize {
        Ok(())
    } else {
        Err(format!(
            "matrix too large: a block of {n} rows needs a graph of {iwlen} integers, beyond the 32-bit integers of the ordering (AMD)"
        ))
    }
}

#[cfg(test)]
mod tests;
