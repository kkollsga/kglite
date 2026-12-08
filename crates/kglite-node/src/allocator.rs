//! Process-global mimalloc maintenance: release hooks for engine `ReleaseScope`s
//! and the exported `trimMemory()` function.
//!
//! Mirrors `crates/kglite-py/src/allocator.rs`: `kglite-node` links mimalloc v2
//! as its `#[global_allocator]` (wrapped in `TrackingAllocator`), so engine
//! bulk-I/O seams (`open`, `checkpoint`, `backup`) need release hooks registered
//! here to return transient decode/serialisation buffers to the OS promptly.

use std::sync::Mutex;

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

struct ScopeState {
    open_scopes: u64,
    saved_purge_delay: std::os::raw::c_long,
}

static SCOPE_STATE: Mutex<ScopeState> = Mutex::new(ScopeState {
    open_scopes: 0,
    saved_purge_delay: 0,
});

/// Wire engine `ReleaseScope`s (load, save, checkpoint, backup) to mimalloc's
/// purge-delay drop and forced collect.
pub(crate) fn register_release_hooks() {
    kglite::api::memory::set_release_hooks(kglite::api::memory::ReleaseHooks {
        enter: begin_scope,
        leave: end_scope,
    });
}

fn begin_scope() {
    let mut state = SCOPE_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if state.open_scopes == 0 {
        // SAFETY: mimalloc's public option API is thread-safe and takes plain integers.
        unsafe {
            state.saved_purge_delay = mi_option_get(MI_OPTION_PURGE_DELAY);
            mi_option_set(MI_OPTION_PURGE_DELAY, 0);
        }
    }
    state.open_scopes += 1;
}

fn end_scope() {
    {
        let mut state = SCOPE_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.open_scopes = state.open_scopes.saturating_sub(1);
        if state.open_scopes == 0 {
            // SAFETY: mimalloc's public option API is thread-safe.
            unsafe {
                mi_option_set(MI_OPTION_PURGE_DELAY, state.saved_purge_delay);
            }
        }
    }
    // SAFETY: `mi_collect` is mimalloc's public thread-safe maintenance entry point.
    unsafe {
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
