//! CodeQL detection canaries for the Rust scan. Never built or shipped.
//!
//! `EXPECT ALERT` functions must be flagged; `EXPECT CLEAN` functions must not.

/// EXPECT ALERT: dereferences a null pointer (rust/access-invalid-pointer).
pub fn null_pointer_read() -> i32 {
    let pointer: *const i32 = std::ptr::null();
    unsafe { *pointer }
}

/// EXPECT CLEAN: the pointer comes from a live reference.
pub fn valid_pointer_read() -> i32 {
    let value = 7;
    let pointer: *const i32 = &value;
    unsafe { *pointer }
}

/// EXPECT ALERT (only: windows): same read, compiled only for Windows. Shows that the
/// Windows scan analyses Windows-only code.
#[cfg(windows)]
pub fn null_pointer_read_windows() -> i32 {
    let pointer: *const i32 = std::ptr::null();
    unsafe { *pointer }
}

/// EXPECT ALERT (only: macos): same read, compiled only for macOS.
#[cfg(target_os = "macos")]
pub fn null_pointer_read_macos() -> i32 {
    let pointer: *const i32 = std::ptr::null();
    unsafe { *pointer }
}
