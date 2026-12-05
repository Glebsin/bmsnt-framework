//! TestApp: test browser for engine features (proving ground).
//! Thin shell: the whole browser lives in the framework library
//! (`bmsnt_framework::testing`).

// no console: a visible console forces DWM composition instead of flip.
// The profiling build is the exception: hotpath prints its report on exit.
#![cfg_attr(not(feature = "hotpath"), windows_subsystem = "windows")]

use anyhow::Result;

#[hotpath::main]
fn main() -> Result<()> {
    bmsnt_framework::logging::init_log("bmsnt_test_browser.log");

    // panics abort silently (windows subsystem has no console) — log them
    std::panic::set_hook(Box::new(|info| {
        bmsnt_framework::elog!("PANIC: {info}");
    }));

    // high priority: fewer scheduling jitters; failure is logged, not fatal
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, SetPriorityClass, HIGH_PRIORITY_CLASS,
        };
        if SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) == 0 {
            bmsnt_framework::elog!("SetPriorityClass(HIGH_PRIORITY_CLASS) failed");
        }
    }
    // optional main-thread core pinning (benchmarking aid, off by default):
    // BMSNT_AFFINITY=<hex mask> pins the main thread, e.g. BMSNT_AFFINITY=FC
    // = cores 2..7 — keeps it away from core 0 where dxgkrnl DPCs land.
    if let Ok(mask) = std::env::var("BMSNT_AFFINITY") {
        let mask = usize::from_str_radix(mask.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        if mask != 0 {
            unsafe {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadAffinityMask,
                };
                let old = SetThreadAffinityMask(GetCurrentThread(), mask);
                if old == 0 {
                    bmsnt_framework::elog!("SetThreadAffinityMask({mask}) failed");
                } else {
                    bmsnt_framework::elog!("main thread affinity: {mask:#x} (was {old:#x})");
                }
            }
        }
    }
    // log fatal errors: GUI-subsystem has no console, an unlogged error
    // means a silent death with an empty-looking log
    unsafe {
        if let Err(e) = bmsnt_framework::testing::run() {
            bmsnt_framework::elog!("FATAL: {e:?}");
            std::process::exit(1);
        }
    }
    bmsnt_framework::elog!("exit: clean");
    Ok(())
}
