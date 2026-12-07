//! Consolidated per-thread state for the core engine.
//!
//! The Python wheel links with `DF_STATIC_TLS` (mimalloc uses initial-exec
//! TLS), so every `thread_local!` in the shared object counts against glibc's
//! 1664-byte static-TLS reserve (`tests/test_extension_static_tls.py`). Keeping
//! all heap-backed and auxiliary engine thread-locals in a single lazily-boxed
//! struct shrinks the engine's static TLS footprint to one `OnceCell<Box<_>>`
//! slot (16 bytes including drop state) while giving each field its own
//! independent `Cell`/`RefCell` so unrelated callers never conflict on borrows.

use std::cell::{Cell, OnceCell, RefCell};

use regex::Regex;

use crate::graph::languages::cypher::planner::schema_check::QueryWarningSink;
use crate::graph::storage::disk::graph::DiskGraph;
use crate::graph::storage::interner::StringInterner;

#[derive(Default)]
pub(crate) struct CoreThreadState {
    pub(crate) regex_local: RefCell<Vec<(String, Regex)>>,
    pub(crate) plan_seen: RefCell<Vec<u64>>,
    pub(crate) statement_id_warnings: RefCell<Option<Vec<(String, String)>>>,
    pub(crate) pending_declared: RefCell<Vec<String>>,
    pub(crate) parked_clone: RefCell<Option<(*const DiskGraph, Box<DiskGraph>)>>,
    pub(crate) xorshift: Cell<u64>,
    pub(crate) serialize_interner: Cell<Option<*const StringInterner>>,
    pub(crate) deserialize_interner: Cell<Option<*mut StringInterner>>,
    pub(crate) strip_properties: Cell<bool>,
    pub(crate) scoped_sink: Cell<Option<QueryWarningSink>>,
}

thread_local! {
    static STATE: OnceCell<Box<CoreThreadState>> = const { OnceCell::new() };
}

/// Access this thread's [`CoreThreadState`], allocating it once on first use.
#[inline]
pub(crate) fn with<R>(f: impl FnOnce(&CoreThreadState) -> R) -> R {
    STATE.with(|slot| f(slot.get_or_init(|| Box::new(CoreThreadState::default()))))
}

/// Access this thread's [`CoreThreadState`] only if already initialized on this
/// thread, returning `None` if uninitialized or during thread teardown.
#[inline]
pub(crate) fn try_with_if_init<R>(f: impl FnOnce(&CoreThreadState) -> R) -> Option<R> {
    STATE
        .try_with(|slot| slot.get().map(|s| f(s)))
        .ok()
        .flatten()
}
