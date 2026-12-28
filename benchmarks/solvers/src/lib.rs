//! The benchmark harness: fastLCA's solver and other sparse and dense LU solvers behind
//! one interface ([`interface`], [`solvers`]), the timing protocol they all run ([`mod@bench`]),
//! the small LCA workloads on that interface ([`workloads`]) and the structural statistics
//! of a matrix ([`matrix_stats`]).

// a comparator is made by its name in `solvers::make`, never by default
#![allow(clippy::new_without_default)]

pub mod bench;
pub mod interface;
pub mod matrix_stats;
pub mod solvers;
pub mod workloads;
