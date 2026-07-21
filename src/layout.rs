//! Compatibility surface for the trainer's scalar CSR store.
//!
//! The law-bearing implementation now lives in the zero-dependency
//! `numerical-layout` workspace crate. These names preserve the existing
//! NightRoad call sites while tiled and future ML layouts migrate to the same
//! package.

#[allow(unused_imports)]
pub use numerical_layout::{Csr, CsrAddress as Addr, CsrIndex as Idx};
