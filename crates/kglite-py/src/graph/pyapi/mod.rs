//! `#[pymethods]` blocks — the PyO3 boundary.
//!
//! These files each declare additional `#[pymethods] impl KnowledgeGraph`
//! blocks on top of the core block in `graph::mod.rs`. PyO3 merges them
//! at class-registration time. Keeping the edge code separated makes
//! the Rust internal / Python ergonomic contract visible.

pub mod algorithms;
pub mod blueprint;
pub(crate) mod borrow;
pub mod connection_pointers;
pub mod embedding_routes;
pub mod export;
pub mod frozen;
pub mod indexes;
pub mod kg_core;
pub mod kg_fluent;
pub mod kg_introspection;
pub mod kg_mutation;
pub(crate) mod lifecycle;
pub mod networkx;
pub(crate) mod quantization;
pub(crate) mod query_defaults;
pub mod recipes;
pub mod relationship_search;
pub mod relationship_vectors;
pub mod result_table;
pub mod result_view;
pub(crate) mod save;
pub mod session;
pub(crate) mod session_durable;
pub mod skills;
pub mod spatial;
pub mod tables;
pub mod timeseries;
pub(crate) mod tls;
pub mod transaction;
pub mod vector;
