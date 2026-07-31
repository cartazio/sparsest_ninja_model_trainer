//! Crash-contained x86 PMC visibility probe.
//!
//! `rdpmc` is privileged unless the OS sets CR4.PCE.  The parent process runs
//! every selector in a child so a #GP/Windows exception is evidence instead of
//! taking down the whole probe.  Success only establishes user-mode RDPMC
//! access; failure does not disprove kernel-driver access to the same PMCs.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::{asm, x86_64::__cpuid_count};
    use std::hint::black_box;
    use std::process::{Child, Command, ExitStatus};
    use std::thread;
    use std::time::{Duration, Instant};

    #[cfg(target_os = "windows")]
    unsafe extern "system" {
        fn SetErrorMode(mode: u32) -> u32;
        fn SetThreadErrorMode(new_mode: u32, old_mode: *mut u32) -> i32;
    }

    #[cfg(target_os = "windows")]
    const SEM_FAILCRITICALERRORS: u32 = 0x0001;
    #[cfg(target_os = "windows")]
    const SEM_NOGPFAULTERRORBOX: u32 = 0x0002;

    #[cfg(target_os = "windows")]
    fn suppress_fault_dialogs() {
        let mode = SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX;
        unsafe {
            SetErrorMode(mode);
            SetThreadErrorMode(mode, std::ptr::null_mut());
        }
    }

    #[cfg(not(target_os = "windows"))]
    fn suppress_fault_dialogs() {}

    const RAW_SELECTORS: [u32; 8] = [0, 1, 2, 3, 4, 5, 0x4000_0000, 0x4000_0001];

    #[inline(never)]
    unsafe fn rdtsc_asm() -> u64 {
        let low: u32;
        let high: u32;
        unsafe {
            asm!(
                "rdtsc",
                lateout("eax") low,
                lateout("edx") high,
                options(nomem, nostack, preserves_flags),
            );
        }
        (u64::from(high) << 32) | u64::from(low)
    }

    #[inline(never)]
    unsafe fn rdpmc_asm(selector: u32) -> u64 {
        let low: u32;
        let high: u32;
        unsafe {
            asm!(
                "rdpmc",
                in("ecx") selector,
                lateout("eax") low,
                lateout("edx") high,
                options(nomem, nostack, preserves_flags),
            );
        }
        (u64::from(high) << 32) | u64::from(low)
    }

    fn deterministic_work() -> u64 {
        let mut value = 0x9e37_79b9_7f4a_7c15_u64;
        for index in 0..1_000_000_u64 {
            value = value
                .wrapping_mul(0xd134_2543_de82_ef95)
                .rotate_left((index & 31) as u32)
                ^ index;
            black_box(value);
        }
        value
    }

    fn spin(seconds: u64) {
        let deadline = Instant::now() + Duration::from_secs(seconds);
        let mut witness = 0_u64;
        while Instant::now() < deadline {
            witness ^= deterministic_work();
            black_box(witness);
        }
        println!("SPIN_CONTROL seconds={seconds} witness=0x{witness:016x}");
    }

    fn child(selector: u32) {
        suppress_fault_dialogs();
        let before = unsafe { rdpmc_asm(selector) };
        let witness = deterministic_work();
        let after = unsafe { rdpmc_asm(selector) };
        println!(
            "RDPMC_CHILD selector=0x{selector:08x} before={before} after={after} \
             delta={} witness=0x{witness:016x}",
            after.wrapping_sub(before)
        );
    }

    fn status_code(status: ExitStatus) -> String {
        match status.code() {
            Some(code) => format!("{code} (0x{:08x})", code as u32),
            None => format!("{status:?}"),
        }
    }

    fn wait_bounded(child: &mut Child, timeout: Duration) -> std::io::Result<Option<ExitStatus>> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = child.try_wait()? {
                return Ok(Some(status));
            }
            if Instant::now() >= deadline {
                child.kill()?;
                let _ = child.wait()?;
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn vendor_string() -> String {
        let leaf = __cpuid_count(0, 0);
        let mut bytes = [0_u8; 12];
        bytes[0..4].copy_from_slice(&leaf.ebx.to_le_bytes());
        bytes[4..8].copy_from_slice(&leaf.edx.to_le_bytes());
        bytes[8..12].copy_from_slice(&leaf.ecx.to_le_bytes());
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn print_cpuid() {
        let basic_max = __cpuid_count(0, 0).eax;
        let extended_max = __cpuid_count(0x8000_0000, 0).eax;
        let architectural_pmu = if basic_max >= 0x0a {
            Some(__cpuid_count(0x0a, 0))
        } else {
            None
        };
        let amd_pmu = if extended_max >= 0x8000_0022 {
            Some(__cpuid_count(0x8000_0022, 0))
        } else {
            None
        };

        println!(
            "PMC_PROBE vendor={} basic_max=0x{basic_max:08x} \
             extended_max=0x{extended_max:08x}",
            vendor_string()
        );
        match architectural_pmu {
            Some(leaf) => println!(
                "CPUID leaf=0x0000000a eax=0x{:08x} ebx=0x{:08x} \
                 ecx=0x{:08x} edx=0x{:08x}",
                leaf.eax, leaf.ebx, leaf.ecx, leaf.edx
            ),
            None => println!("CPUID leaf=0x0000000a unavailable"),
        }
        match amd_pmu {
            Some(leaf) => println!(
                "CPUID leaf=0x80000022 eax=0x{:08x} ebx=0x{:08x} \
                 ecx=0x{:08x} edx=0x{:08x}",
                leaf.eax, leaf.ebx, leaf.ecx, leaf.edx
            ),
            None => println!("CPUID leaf=0x80000022 unavailable"),
        }
    }

    fn parent() -> std::io::Result<()> {
        print_cpuid();

        let tsc_before = unsafe { rdtsc_asm() };
        let witness = deterministic_work();
        let tsc_after = unsafe { rdtsc_asm() };
        println!(
            "RDTSC_CONTROL before={tsc_before} after={tsc_after} delta={} \
             witness=0x{witness:016x}",
            tsc_after.wrapping_sub(tsc_before)
        );

        let executable = std::env::current_exe()?;
        for selector in RAW_SELECTORS {
            let mut child = Command::new(&executable)
                .arg("--rdpmc-child")
                .arg(format!("0x{selector:08x}"))
                .spawn()?;
            match wait_bounded(&mut child, Duration::from_secs(2))? {
                Some(status) => println!(
                    "RDPMC_PARENT selector=0x{selector:08x} success={} status={}",
                    status.success(),
                    status_code(status)
                ),
                None => println!(
                    "RDPMC_PARENT selector=0x{selector:08x} success=false \
                     status=timeout_after_2s"
                ),
            }
        }
        Ok(())
    }

    fn parse_selector(text: &str) -> Result<u32, String> {
        let digits = text
            .strip_prefix("0x")
            .or_else(|| text.strip_prefix("0X"))
            .unwrap_or(text);
        u32::from_str_radix(digits, 16)
            .map_err(|error| format!("invalid hexadecimal selector {text:?}: {error}"))
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        // Establish the no-dialog mode before spawning fault-isolation children;
        // Windows children inherit the process error mode.
        suppress_fault_dialogs();
        let arguments: Vec<String> = std::env::args().collect();
        if arguments.get(1).map(String::as_str) == Some("--rdpmc-child") {
            let selector = parse_selector(
                arguments
                    .get(2)
                    .ok_or("--rdpmc-child requires a selector")?,
            )?;
            child(selector);
            return Ok(());
        }
        if arguments.get(1).map(String::as_str) == Some("--spin-seconds") {
            let seconds = arguments
                .get(2)
                .ok_or("--spin-seconds requires a duration")?
                .parse()?;
            spin(seconds);
            return Ok(());
        }
        parent()?;
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    x86::main()
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    eprintln!("rdpmc_probe requires x86_64");
    std::process::exit(2);
}
