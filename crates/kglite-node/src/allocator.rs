//! Process-global mimalloc maintenance: release hooks for engine `ReleaseScope`s
//! and the exported `trimMemory()` function.
//!
//! Mirrors `crates/kglite-py/src/allocator.rs`: `kglite-node` links mimalloc v2
//! as its `#[global_allocator]` (wrapped in `TrackingAllocator`), so engine
//! bulk-I/O seams (`open`, `checkpoint`, `backup`) need release hooks registered
//! here to return transient decode/serialisation buffers to the OS promptly.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

extern "C" {
    /// `void mi_collect(bool force)`.
    fn mi_collect(force: bool);
    /// `long mi_option_get(mi_option_t option)`.
    fn mi_option_get(option: i32) -> std::os::raw::c_long;
    /// `void mi_option_set(mi_option_t option, long value)`.
    fn mi_option_set(option: i32, value: std::os::raw::c_long);
}

/// `mi_option_purge_delay` in the vendored mimalloc v2 `mi_option_e`.
const MI_OPTION_PURGE_DELAY: i32 = 15;

static OPEN_SCOPES: AtomicU64 = AtomicU64::new(0);
static SAVED_PURGE_DELAY: AtomicI64 = AtomicI64::new(0);

/// Wire engine `ReleaseScope`s (load, save, checkpoint, backup) to mimalloc's
/// purge-delay drop and forced collect.
pub(crate) fn register_release_hooks() {
    kglite::api::memory::set_release_hooks(kglite::api::memory::ReleaseHooks {
        enter: begin_scope,
        leave: end_scope,
    });
}

fn begin_scope() {
    if OPEN_SCOPES.fetch_add(1, Ordering::SeqCst) == 0 {
        // SAFETY: mimalloc's public option API is thread-safe and takes plain integers.
        unsafe {
            SAVED_PURGE_DELAY.store(
                mi_option_get(MI_OPTION_PURGE_DELAY) as i64,
                Ordering::SeqCst,
            );
            mi_option_set(MI_OPTION_PURGE_DELAY, 0);
        }
    }
}

fn end_scope() {
    // SAFETY: mimalloc's option and collect entry points are thread-safe.
    unsafe {
        if OPEN_SCOPES.fetch_sub(1, Ordering::SeqCst) == 1 {
            mi_option_set(
                MI_OPTION_PURGE_DELAY,
                SAVED_PURGE_DELAY.load(Ordering::SeqCst) as _,
            );
        }
        mi_collect(true);
    }
}

/// Force mimalloc to return freed pages to the operating system.
pub(crate) fn collect() {
    // SAFETY: `mi_collect` is mimalloc's public thread-safe maintenance entry point.
    unsafe {
        mi_collect(true);
    }
}
