//! Feature-gated allocation counters for causal phase profiling.
//!
//! The allocator performs only atomic arithmetic: no allocation, locking, stack
//! unwinding, or symbolization inside allocation paths. Reports are snapshots,
//! so formatting done by a report cannot contaminate the interval it reports.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub struct CountingAllocator;

static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static CALLS_64: AtomicU64 = AtomicU64::new(0);
static CALLS_8K: AtomicU64 = AtomicU64::new(0);
static CALLS_16K: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record(size: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(size as u64, Relaxed);
    match size {
        64 => {
            CALLS_64.fetch_add(1, Relaxed);
        }
        8192 => {
            CALLS_8K.fetch_add(1, Relaxed);
        }
        16384 => {
            CALLS_16K.fetch_add(1, Relaxed);
        }
        _ => {}
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[derive(Clone, Copy)]
pub struct Snapshot {
    calls: u64,
    bytes: u64,
    calls_64: u64,
    calls_8k: u64,
    calls_16k: u64,
}

impl Snapshot {
    pub fn now() -> Self {
        Self {
            calls: CALLS.load(Relaxed),
            bytes: BYTES.load(Relaxed),
            calls_64: CALLS_64.load(Relaxed),
            calls_8k: CALLS_8K.load(Relaxed),
            calls_16k: CALLS_16K.load(Relaxed),
        }
    }

    pub fn report_since(self, phase: &str) {
        let end = Self::now();
        eprintln!(
            "# alloc phase={phase} calls={} bytes={} size64={} size8192={} size16384={}",
            end.calls - self.calls,
            end.bytes - self.bytes,
            end.calls_64 - self.calls_64,
            end.calls_8k - self.calls_8k,
            end.calls_16k - self.calls_16k,
        );
    }
}
