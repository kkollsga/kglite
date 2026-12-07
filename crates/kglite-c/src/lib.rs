//! # kglite-c — C ABI for the kglite knowledge graph engine.
//!
//! Non-Rust bindings (Go via cgo, JavaScript via napi, JVM via JNI,
//! .NET via P/Invoke, …) consume a single C header
//! (`include/kglite.h`) rather than re-implementing wrappers in
//! their host language. This crate is glue — the engine itself
//! lives in `kglite`, and `kglite-c` exposes a curated subset via
//! `#[no_mangle] extern "C"` functions.
//!
//! See `docs/rust/c-abi.md` in the kglite repo for the design
//! conventions (naming, ownership, error pattern, JSON-at-boundary
//! choices) and `crates/kglite-c/README.md` for the user-facing
//! quickstart.
//!
//! ## Module structure
//!
//! - [`abi`] — ABI version probe + status code helpers.
//! - [`cancel`] — `KgliteCancelToken`, the cancel handle for a running query.
//! - [`cursor`] — `KgliteCursor`, a read query pulled in batches (bounded
//!   memory for a plain `MATCH … RETURN`).
//! - [`status`] — `KgliteStatusCode` enum + `KgErrorCode` mapping.
//! - [`strings`] — owned-out-string allocation + `kglite_free_string`.
//! - [`graph`] — `KgliteGraph` opaque handle + load/save/free.
//! - [`open`] — `KgliteWriterLease` opaque handle + mode-aware
//!   open-or-create.
//! - [`lifecycle`] — `kglite_open_session` (durable open with lease and
//!   recovery), `sync`, `checkpoint` and `close`.
//! - [`session`] — `KgliteSession` opaque handle + execute_read /
//!   execute_mut.
//! - [`tx`] — `KgliteTx` explicit transactions on a session.
//! - [`embeddings`] — packed-float embedding ingest + vector-index build on
//!   the session.
//! - [`schema`] — declarative schema installation (`kglite_define_schema`),
//!   sharing Python's one schema dialect.
//! - [`ontology`] — ontology declaration (`kglite_session_define_ontology`),
//!   sharing Python's one ontology dialect.
//! - [`result`] — `KgliteCypherResult` opaque handle + JSON accessors.
//! - [`alloc`] — tracking global allocator + `kglite_memory_stats` / `kglite_memory_reset_peak`.
//!
//! Each submodule's items are re-exported at the crate root so the
//! generated `kglite.h` is a flat namespace.

pub mod abi;
pub mod alloc;
pub mod cancel;
pub mod cursor;
pub mod details;
pub mod embedder;
pub mod embeddings;
pub mod export;
mod ffi;
pub mod graph;
pub mod lifecycle;
pub mod ontology;
pub mod open;
pub mod result;
pub mod schema;
pub mod session;
pub mod status;
pub mod strings;
pub mod text_indexes;
pub mod tx;

// Re-export every C-ABI item at the crate root. cbindgen picks
// items up from any module reachable via this crate, but the
// flat structure here keeps the generated header tidy and easier
// for binding authors to navigate.
pub use abi::*;
pub use alloc::*;
pub use cancel::*;
pub use cursor::*;
pub use details::*;
pub use embedder::*;
pub use embeddings::*;
pub use export::*;
pub use graph::*;
pub use lifecycle::*;
pub use ontology::*;
pub use open::*;
pub use result::*;
pub use schema::*;
pub use session::*;
pub use status::*;
pub use strings::*;
pub use text_indexes::*;
pub use tx::*;
