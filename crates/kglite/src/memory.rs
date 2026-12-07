//! Process-wide sharded tracking global allocator and Rust-heap statistics.
//!
//! Bindings that ship their own `#[global_allocator]` (`kglite-c`, `kglite-node`)
//! wrap their underlying allocator (typically `mimalloc::MiMalloc`) in
//! [`TrackingAllocator`] so callers can observe the Rust-side heap via
//! [`stats`] and reset the high-water mark via [`reset_peak`]. Core itself does
//! not install a global allocator.
//!
//! Only allocations made through the wrapped Rust global allocator are counted;
//! any host runtime heap (Node/V8, the JVM, Go, Python, ...) is separate and
//! invisible here.
//!
//! Tallies are sharded across [`SHARDS`] cache-line-padded slots so concurrent
//! threads do not contend on shared global atomics (which previously caused
//! 64-thread C-ABI throughput to collapse from ~50k req/s to ~2.1k req/s). The
//! peak is a monitoring high-water mark: folded every [`PEAK_FOLD_EVERY`]
//! allocations per slot, on any allocation of at least [`PEAK_FOLD_BYTES`], and
//! at every [`stats`] reading, so a short sub-megabyte spike between folds can
//! be missed.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};

const SHARDS: usize = 64;
const PEAK_FOLD_EVERY: u64 = 1024;
const PEAK_FOLD_BYTES: u64 = 1 << 20;

/// One thread's tallies, padded so two slots never share a cache line.
#[repr(align(128))]
struct Shard {
    /// Bytes allocated minus bytes freed through this slot. Signed: a thread
    /// may free what another allocated, so one slot can go negative; the sum
    /// over all slots is the live total.
    live: AtomicI64,
    allocs: AtomicU64,
}

static SHARD_TALLIES: [Shard; SHARDS] = [const {
    Shard {
        live: AtomicI64::new(0),
        allocs: AtomicU64::new(0),
    }
}; SHARDS];
static PEAK: AtomicU64 = AtomicU64::new(0);
static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    // `const` init and no destructor: reading it never allocates and stays
    // valid during thread teardown, which an allocator hook requires.
    static SHARD: Cell<usize> = const { Cell::new(usize::MAX) };
}

fn shard() -> &'static Shard {
    let index = SHARD.with(|slot| {
        let mut index = slot.get();
        if index == usize::MAX {
            index = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) % SHARDS;
            slot.set(index);
        }
        index
    });
    &SHARD_TALLIES[index]
}

fn live_bytes() -> u64 {
    let sum: i64 = SHARD_TALLIES
        .iter()
        .map(|s| s.live.load(Ordering::Relaxed))
        .fold(0i64, i64::wrapping_add);
    sum.max(0) as u64
}

fn record_alloc(size: u64) {
    let shard = shard();
    let count = shard.allocs.fetch_add(1, Ordering::Relaxed) + 1;
    shard.live.fetch_add(size as i64, Ordering::Relaxed);
    if size >= PEAK_FOLD_BYTES || count.is_multiple_of(PEAK_FOLD_EVERY) {
        PEAK.fetch_max(live_bytes(), Ordering::Relaxed);
    }
}

fn record_free(size: u64) {
    shard().live.fetch_sub(size as i64, Ordering::Relaxed);
}

/// Process-wide Rust-heap statistics reported by [`stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryStats {
    /// Current live Rust-heap bytes (allocated minus freed).
    pub current_bytes: u64,
    /// Peak live Rust-heap bytes since process start (or the last [`reset_peak`]).
    pub peak_bytes: u64,
    /// Total number of allocations since process start (monotonic).
    pub total_allocs: u64,
}

/// Return current process-wide Rust-heap statistics from [`TrackingAllocator`].
///
/// Returns zeros if no `TrackingAllocator` has been installed as the process's
/// `#[global_allocator]`.
pub fn stats() -> MemoryStats {
    let current_bytes = live_bytes();
    // Fold this reading into PEAK so every snapshot preserves peak >= current.
    let peak_bytes = PEAK.fetch_max(current_bytes, Ordering::Relaxed);
    let total_allocs = SHARD_TALLIES
        .iter()
        .map(|s| s.allocs.load(Ordering::Relaxed))
        .sum();
    MemoryStats {
        current_bytes,
        peak_bytes: peak_bytes.max(current_bytes),
        total_allocs,
    }
}

/// Reset the tracked peak live bytes to the current live byte count.
///
/// Returns the previous peak live byte count.
pub fn reset_peak() -> u64 {
    let current = live_bytes();
    PEAK.swap(current, Ordering::Relaxed).max(current)
}

/// Global allocator wrapper that tallies live bytes, peak live bytes, and
/// allocation count in sharded counters while delegating to `A`.
pub struct TrackingAllocator<A>(pub A);

impl<A> TrackingAllocator<A> {
    /// Wrap `inner` in a tracking allocator (usable in `static` initializers).
    pub const fn new(inner: A) -> Self {
        Self(inner)
    }
}

// SAFETY: every method forwards to `A` (a sound `GlobalAlloc`) and only adds
// lock-free bookkeeping; we never return a pointer `A` did not produce.
// `realloc` is forwarded so in-place growth stays in place, counting as one
// allocation and shifting the live-byte tally by the size delta.
unsafe impl<A: GlobalAlloc> GlobalAlloc for TrackingAllocator<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { self.0.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size() as u64);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { self.0.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size() as u64);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { self.0.dealloc(ptr, layout) };
        record_free(layout.size() as u64);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { self.0.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            let old = layout.size() as u64;
            let size = new_size as u64;
            if size >= old {
                record_alloc(size - old);
            } else {
                let shard = shard();
                shard.allocs.fetch_add(1, Ordering::Relaxed);
                shard.live.fetch_sub((old - size) as i64, Ordering::Relaxed);
            }
        }
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::System;

    #[test]
    fn tracking_allocator_counts_alloc_realloc_dealloc_and_reset_peak() {
        let alloc = TrackingAllocator::new(System);
        let before = stats();

        let small = Layout::from_size_align(4096, 8).unwrap();
        let big_size = 2 * 1024 * 1024;
        // SAFETY: valid non-zero layout; pointer is deallocated with matching layout.
        unsafe {
            let p1 = alloc.alloc(small);
            assert!(!p1.is_null());
            let after_small = stats();
            assert!(after_small.current_bytes >= before.current_bytes + 4096);
            assert!(after_small.total_allocs >= before.total_allocs + 1);

            let p1 = alloc.realloc(p1, small, big_size);
            assert!(!p1.is_null());
            let at_peak = stats();
            assert!(at_peak.current_bytes >= before.current_bytes + big_size as u64);
            assert!(at_peak.peak_bytes >= at_peak.current_bytes);

            let big_layout = Layout::from_size_align(big_size, 8).unwrap();
            alloc.dealloc(p1, big_layout);

            let after_free = stats();
            assert!(after_free.current_bytes < at_peak.current_bytes);
            assert!(after_free.peak_bytes >= at_peak.peak_bytes);

            let prev_peak = reset_peak();
            assert!(prev_peak >= at_peak.peak_bytes);
            let after_reset = stats();
            assert!(after_reset.peak_bytes < prev_peak);
            assert!(after_reset.peak_bytes >= after_reset.current_bytes);

            let p2 = alloc.alloc_zeroed(small);
            assert!(!p2.is_null());
            assert_eq!(*p2, 0);
            alloc.dealloc(p2, small);
        }
    }
}
