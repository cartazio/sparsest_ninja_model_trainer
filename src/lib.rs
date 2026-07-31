//! Reusable kernels extracted from the sparse CML experimental binary.

pub mod attention_support;
pub mod attention_workstream;
pub mod bidi_tree;
pub mod budget;
pub mod dense_kernels;
pub mod electrical;
pub mod keccak;
pub mod perf;
pub mod prime_attention_8;
pub mod prime_change_set;
pub mod sampling;
pub mod scalar_ordering;
pub mod static_paged_attention;
pub mod static_paged_qkv;
pub mod streaming_sink_attention;
