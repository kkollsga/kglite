//! Consolidated per-thread state for the Python binding.
//!
//! Keeps `kglite-py`'s thread-local guards (`HELD`, `CALLBACK_WRITES`,
//! `IN_CALLBACK`) in one lazily-boxed slot so they consume a single 16-byte
//! `OnceCell<Box<_>>` entry in the Linux extension's static TLS block
//! (`tests/test_extension_static_tls.py`).

use std::cell::{Cell, OnceCell, RefCell};

#[derive(Default)]
pub(crate) struct PyThreadState {
    /// Active `Session` pointers currently inside a callback-capable write on
    /// this thread (at most a couple nested calls, so linear scan beats hashing
    /// and avoids `RandomState` in TLS).
    pub(crate) callback_writes: RefCell<Vec<usize>>,
    /// Borrows this thread holds right now: `(cell address, exclusive)`.
    pub(crate) held: RefCell<Vec<(usize, bool)>>,
    /// Nesting depth of active Python embedder callbacks on this thread.
    pub(crate) in_callback: Cell<u32>,
}

thread_local! {
    static STATE: OnceCell<Box<PyThreadState>> = const { OnceCell::new() };
}

/// Access this thread's [`PyThreadState`], allocating it once on first use.
#[inline]
pub(crate) fn with<R>(f: impl FnOnce(&PyThreadState) -> R) -> R {
    STATE.with(|slot| f(slot.get_or_init(|| Box::new(PyThreadState::default()))))
}

/// Access this thread's [`PyThreadState`] only if already initialized on this
/// thread, returning `None` if uninitialized or during thread teardown.
#[inline]
pub(crate) fn try_with_if_init<R>(f: impl FnOnce(&PyThreadState) -> R) -> Option<R> {
    STATE
        .try_with(|slot| slot.get().map(|s| f(s)))
        .ok()
        .flatten()
}
