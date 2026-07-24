//! Linux `perf_event_open(2)` counters without a dependency on the `perf` executable.
//!
//! Counters are per-thread and user-space only (`exclude_kernel`, `exclude_hv`).  A denied
//! or unsupported counter remains explicitly unavailable in the report; it is never replaced
//! by a timer and mislabeled as a hardware event.

#[cfg(target_os = "linux")]
use std::ffi::c_void;
use std::time::{Duration, Instant};

#[cfg(target_arch = "x86_64")]
const SYS_PERF_EVENT_OPEN: isize = 298;
#[cfg(target_arch = "aarch64")]
const SYS_PERF_EVENT_OPEN: isize = 241;

const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_TYPE_SOFTWARE: u32 = 1;
const PERF_TYPE_HW_CACHE: u32 = 3;
const IOC_ENABLE: usize = 0x2400;
const IOC_DISABLE: usize = 0x2401;
const IOC_RESET: usize = 0x2403;

#[repr(C)]
#[derive(Default)]
struct PerfEventAttr {
    type_: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn syscall(number: isize, ...) -> isize;
    fn ioctl(fd: i32, request: usize, ...) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
}

#[derive(Clone, Copy)]
struct EventDef {
    name: &'static str,
    type_: u32,
    config: u64,
}

const fn cache(cache: u64, op: u64, result: u64) -> u64 {
    cache | (op << 8) | (result << 16)
}

const EVENTS: &[EventDef] = &[
    EventDef {
        name: "cycles",
        type_: PERF_TYPE_HARDWARE,
        config: 0,
    },
    EventDef {
        name: "instructions",
        type_: PERF_TYPE_HARDWARE,
        config: 1,
    },
    EventDef {
        name: "cache_references",
        type_: PERF_TYPE_HARDWARE,
        config: 2,
    },
    EventDef {
        name: "cache_misses",
        type_: PERF_TYPE_HARDWARE,
        config: 3,
    },
    EventDef {
        name: "branches",
        type_: PERF_TYPE_HARDWARE,
        config: 4,
    },
    EventDef {
        name: "branch_misses",
        type_: PERF_TYPE_HARDWARE,
        config: 5,
    },
    EventDef {
        name: "stalled_frontend_cycles",
        type_: PERF_TYPE_HARDWARE,
        config: 7,
    },
    EventDef {
        name: "stalled_backend_cycles",
        type_: PERF_TYPE_HARDWARE,
        config: 8,
    },
    EventDef {
        name: "reference_cycles",
        type_: PERF_TYPE_HARDWARE,
        config: 9,
    },
    EventDef {
        name: "l1d_loads",
        type_: PERF_TYPE_HW_CACHE,
        config: cache(0, 0, 0),
    },
    EventDef {
        name: "l1d_load_misses",
        type_: PERF_TYPE_HW_CACHE,
        config: cache(0, 0, 1),
    },
    EventDef {
        name: "llc_loads",
        type_: PERF_TYPE_HW_CACHE,
        config: cache(2, 0, 0),
    },
    EventDef {
        name: "llc_load_misses",
        type_: PERF_TYPE_HW_CACHE,
        config: cache(2, 0, 1),
    },
    EventDef {
        name: "task_clock_ns",
        type_: PERF_TYPE_SOFTWARE,
        config: 1,
    },
    EventDef {
        name: "page_faults",
        type_: PERF_TYPE_SOFTWARE,
        config: 2,
    },
    EventDef {
        name: "context_switches",
        type_: PERF_TYPE_SOFTWARE,
        config: 3,
    },
    EventDef {
        name: "cpu_migrations",
        type_: PERF_TYPE_SOFTWARE,
        config: 4,
    },
    EventDef {
        name: "minor_faults",
        type_: PERF_TYPE_SOFTWARE,
        config: 5,
    },
    EventDef {
        name: "major_faults",
        type_: PERF_TYPE_SOFTWARE,
        config: 6,
    },
];

struct Counter {
    name: &'static str,
    fd: Option<i32>,
    total: u128,
    error: Option<String>,
}

impl Counter {
    #[cfg(target_os = "linux")]
    fn open(def: EventDef) -> Self {
        // disabled | exclude_kernel | exclude_hv
        let attr = PerfEventAttr {
            type_: def.type_,
            size: 64,
            config: def.config,
            flags: 1 | (1 << 5) | (1 << 6),
            ..PerfEventAttr::default()
        };
        let fd = unsafe {
            syscall(
                SYS_PERF_EVENT_OPEN,
                &attr as *const PerfEventAttr,
                0i32,
                -1i32,
                -1i32,
                0u64,
            )
        };
        if fd < 0 {
            Self {
                name: def.name,
                fd: None,
                total: 0,
                error: Some(std::io::Error::last_os_error().to_string()),
            }
        } else {
            Self {
                name: def.name,
                fd: Some(fd as i32),
                total: 0,
                error: None,
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn open(def: EventDef) -> Self {
        Self {
            name: def.name,
            fd: None,
            total: 0,
            error: Some("perf_event_open is Linux-only; wall timer remains available".to_string()),
        }
    }
    fn start(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(fd) = self.fd {
            unsafe {
                ioctl(fd, IOC_RESET, 0usize);
                ioctl(fd, IOC_ENABLE, 0usize);
            }
        }
    }
    fn stop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(fd) = self.fd {
            unsafe {
                ioctl(fd, IOC_DISABLE, 0usize);
            }
            let mut value = 0u64;
            let n = unsafe { read(fd, &mut value as *mut u64 as *mut c_void, 8) };
            if n == 8 {
                self.total += value as u128;
            } else if self.error.is_none() {
                self.error = Some(std::io::Error::last_os_error().to_string());
            }
        }
    }
}

impl Drop for Counter {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(fd) = self.fd {
            unsafe {
                close(fd);
            }
        }
    }
}

pub struct Region {
    name: &'static str,
    counters: Vec<Counter>,
    wall: Duration,
    start: Option<Instant>,
    calls: u64,
    #[cfg(feature = "tracy")]
    tracy_span: Option<tracy_client::Span>,
}

impl Region {
    fn new(name: &'static str, counters_enabled: bool) -> Self {
        Self {
            name,
            counters: if counters_enabled {
                EVENTS.iter().copied().map(Counter::open).collect()
            } else {
                Vec::new()
            },
            wall: Duration::ZERO,
            start: None,
            calls: 0,
            #[cfg(feature = "tracy")]
            tracy_span: None,
        }
    }
    fn start(&mut self) {
        assert!(
            self.start.is_none(),
            "perf region {} started twice",
            self.name
        );
        #[cfg(feature = "tracy")]
        {
            assert!(
                self.tracy_span.is_none(),
                "Tracy region {} started twice",
                self.name
            );
            self.tracy_span = Some(
                tracy_client::Client::running()
                    .expect("Tracy profiling region without a running client")
                    .span_alloc(Some(self.name), "NightRoad phase", file!(), line!(), 0),
            );
        }
        for c in &mut self.counters {
            c.start();
        }
        self.start = Some(Instant::now());
    }
    fn stop(&mut self) {
        if let Some(t) = self.start.take() {
            self.wall += t.elapsed();
            self.calls += 1;
            for c in &mut self.counters {
                c.stop();
            }
            #[cfg(feature = "tracy")]
            {
                self.tracy_span = None;
            }
        }
    }
}

/// Fixed subsystem ledger; enable it with `--perf_events 1`.
pub struct Profiler {
    active: bool,
    report_enabled: bool,
    regions: Vec<Region>,
}

impl Profiler {
    pub fn new(enabled: bool) -> Self {
        let names = [
            "linear_fwd",
            "attention_core",
            "mlp_core",
            "linear_bwd",
            "mlp_bwd",
            "attention_bwd",
            "projection_bwd",
            "collector",
            "optimizer",
            "electrical_tree",
            "electrical_factor",
            "electrical_solve",
            "electrical_bridge_rank",
            "end_to_end",
        ];
        let active = enabled || cfg!(feature = "tracy");
        Self {
            active,
            report_enabled: enabled,
            regions: if active {
                names
                    .into_iter()
                    .map(|name| Region::new(name, enabled))
                    .collect()
            } else {
                Vec::new()
            },
        }
    }
    pub fn start(&mut self, name: &'static str) {
        if !self.active {
            return;
        }
        self.regions
            .iter_mut()
            .find(|r| r.name == name)
            .expect("known perf region")
            .start();
    }
    pub fn stop(&mut self, name: &'static str) {
        if !self.active {
            return;
        }
        self.regions
            .iter_mut()
            .find(|r| r.name == name)
            .expect("known perf region")
            .stop();
    }
    pub fn report(&self) {
        if !self.report_enabled {
            return;
        }
        println!("PERF\tregion\tcalls\twall_ns\tevent\tvalue\tstatus");
        for r in &self.regions {
            for c in &r.counters {
                match (&c.fd, &c.error) {
                    (Some(_), None) => println!(
                        "PERF\t{}\t{}\t{}\t{}\t{}\tok",
                        r.name,
                        r.calls,
                        r.wall.as_nanos(),
                        c.name,
                        c.total
                    ),
                    (_, error) => println!(
                        "PERF\t{}\t{}\t{}\t{}\tNA\tunavailable:{}",
                        r.name,
                        r.calls,
                        r.wall.as_nanos(),
                        c.name,
                        error.as_deref().unwrap_or("counter closed")
                    ),
                }
            }
        }
    }
}
