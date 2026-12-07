//! Tracking global allocator + memory stats for the C ABI.
//!
//! `kglite-c` installs `kglite::api::memory::TrackingAllocator<MiMalloc>` so a
//! binding can observe the Rust-side heap via [`kglite_memory_stats`] — current
//! live bytes, peak since process start (or the last
//! [`kglite_memory_reset_peak`]), and total allocation count. Counters are
//! process-wide.
//!
//! mimalloc rather than the system allocator because the engine is
//! allocation-heavy: on macOS, engine-bound queries through this library ran
//! 22–32% slower on the system allocator (release builds, measured
//! 2026-09-25). It is the v2 line, pinned for the reason the wheel pins it.
//!
//! Only allocations made through the Rust global allocator are counted;
//! the host runtime's own heap (Go, the JVM, Node, …) is separate and
//! invisible here.

use kglite::api::memory::{reset_peak, stats, TrackingAllocator};
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: TrackingAllocator<MiMalloc> = TrackingAllocator::new(MiMalloc);

/// Rust-heap statistics from kglite's tracking allocator.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KgMemStats {
    /// Current live Rust-heap bytes (allocated minus freed).
    pub current_bytes: u64,
    /// Peak live Rust-heap bytes since process start (or last reset).
    pub peak_bytes: u64,
    /// Total number of allocations since process start (monotonic).
    pub total_allocs: u64,
}

/// Return current Rust-heap statistics from kglite's tracking allocator.
/// Counts only allocations through the Rust global allocator — the host
/// runtime's own heap is separate. Useful for a binding to surface
/// kglite's memory footprint in its own metrics.
#[no_mangle]
pub extern "C" fn kglite_memory_stats() -> KgMemStats {
    crate::ffi::value_boundary(
        KgMemStats {
            current_bytes: 0,
            peak_bytes: 0,
            total_allocs: 0,
        },
        || {
            let s = stats();
            KgMemStats {
                current_bytes: s.current_bytes,
                peak_bytes: s.peak_bytes,
                total_allocs: s.total_allocs,
            }
        },
    )
}

/// Reset the tracked peak live Rust-heap byte counter to the current live byte
/// count. Useful for measuring peak memory across a single workload or test.
#[no_mangle]
pub extern "C" fn kglite_memory_reset_peak() {
    crate::ffi::void_boundary(|| {
        let _ = reset_peak();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_stats_track_allocations() {
        let before = kglite_memory_stats();
        // Force some heap traffic the optimizer can't elide.
        let v: Vec<u64> = (0..10_000).collect();
        let after = kglite_memory_stats();
        assert!(after.total_allocs >= before.total_allocs);
        assert!(after.peak_bytes >= after.current_bytes);
        // Keep `v` alive across the second reading.
        assert_eq!(v.len(), 10_000);
    }

    /// Serialise tests that make tens-of-MiB allocations so their tallies do
    /// not land inside each other's before/after measurement window.
    static LARGE_ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A realloc moves the live-byte tally by the size difference. The
    /// counters are process-wide and other tests run concurrently, so the
    /// check allows a margin far below the 64 MiB it measures.
    #[test]
    fn realloc_moves_the_live_byte_tally() {
        let _guard = LARGE_ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const MIB: u64 = 1 << 20;
        let mut buffer: Vec<u8> = Vec::with_capacity(MIB as usize);
        buffer.push(1);
        let before = kglite_memory_stats().current_bytes;
        buffer.reserve_exact(65 * MIB as usize);
        let grown = kglite_memory_stats().current_bytes;
        let delta = grown.wrapping_sub(before) as i64;
        assert!(
            (32 * MIB as i64..96 * MIB as i64).contains(&delta),
            "a 64 MiB growth moved the tally by {delta} bytes"
        );
        drop(buffer);
    }

    #[test]
    fn reset_peak_lowers_peak_after_free() {
        let _guard = LARGE_ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const MIB: usize = 1 << 20;
        let buffer: Vec<u8> = vec![1u8; 32 * MIB];
        let at_peak = kglite_memory_stats();
        assert!(at_peak.peak_bytes >= 32 * MIB as u64);
        drop(buffer);
        kglite_memory_reset_peak();
        let after = kglite_memory_stats();
        assert!(after.peak_bytes >= after.current_bytes);
        assert!(
            after.peak_bytes < at_peak.peak_bytes,
            "expected reset peak ({}) below previous peak ({})",
            after.peak_bytes,
            at_peak.peak_bytes
        );
    }
}
