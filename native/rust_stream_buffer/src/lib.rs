//! Small C ABI stream accumulator used by the Python gateway.
//!
//! The gateway still owns delivery policy and rendering. This library only
//! stores two byte buffers: the active segment and the complete turn ledger.
//! Keeping the append operation native avoids repeatedly reallocating Python
//! strings for every streamed delta.
//!
//! The two views are written independently. The gateway appends every delta to
//! the ledger, but only to the active view while the reply is still being
//! shown: once a reply is handed off as a file, the active view stops taking
//! new text while the ledger keeps the whole turn. `hermes_stream_buffer_append`
//! therefore takes a flag for the active view.
//!
//! Each view carries a version counter. The Python wrapper reads a view far
//! more often than it mutates it, and a version lets the wrapper keep the
//! materialized string it already has instead of copying the whole buffer out
//! again for every read between two writes.

#![allow(clippy::missing_safety_doc)]

use std::alloc::{alloc, Layout};
use std::ptr;

#[repr(C)]
pub struct HermesStreamBuffer {
    active: Vec<u8>,
    ledger: Vec<u8>,
    active_version: u64,
    ledger_version: u64,
}

unsafe fn input_slice<'a>(data: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if data.is_null() {
        return None;
    }
    Some(std::slice::from_raw_parts(data, len))
}

unsafe fn output_copy(data: &[u8], out: *mut u8, capacity: usize) -> usize {
    let required = data.len();
    let count = required.min(capacity);
    if count > 0 && out.is_null() {
        return required;
    }
    if count > 0 {
        ptr::copy_nonoverlapping(data.as_ptr(), out, count);
    }
    required
}

fn replace_bytes(target: &mut Vec<u8>, bytes: &[u8]) -> bool {
    if target.try_reserve(bytes.len()).is_err() {
        return false;
    }
    target.clear();
    target.extend_from_slice(bytes);
    true
}

#[no_mangle]
pub extern "C" fn hermes_stream_buffer_new() -> *mut HermesStreamBuffer {
    let layout = Layout::new::<HermesStreamBuffer>();
    let raw = unsafe { alloc(layout).cast::<HermesStreamBuffer>() };
    if raw.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        ptr::write(
            raw,
            HermesStreamBuffer {
                active: Vec::new(),
                ledger: Vec::new(),
                active_version: 0,
                ledger_version: 0,
            },
        );
    }
    raw
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_free(buffer: *mut HermesStreamBuffer) {
    if !buffer.is_null() {
        let layout = Layout::new::<HermesStreamBuffer>();
        ptr::drop_in_place(buffer);
        std::alloc::dealloc(buffer.cast::<u8>(), layout);
    }
}

/// Append `data` to the ledger, and to the active view only when `to_active`
/// is non-zero. A rejected write leaves both views unchanged.
#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_append(
    buffer: *mut HermesStreamBuffer,
    data: *const u8,
    len: usize,
    to_active: i32,
) -> i32 {
    let Some(bytes) = input_slice(data, len) else {
        return 0;
    };
    let Some(state) = buffer.as_mut() else {
        return 0;
    };
    if state.ledger.try_reserve(bytes.len()).is_err() {
        return 0;
    }
    if to_active != 0 && state.active.try_reserve(bytes.len()).is_err() {
        return 0;
    }
    if to_active != 0 {
        state.active.extend_from_slice(bytes);
        state.active_version = state.active_version.wrapping_add(1);
    }
    state.ledger.extend_from_slice(bytes);
    state.ledger_version = state.ledger_version.wrapping_add(1);
    1
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_set_active(
    buffer: *mut HermesStreamBuffer,
    data: *const u8,
    len: usize,
) -> i32 {
    let Some(bytes) = input_slice(data, len) else {
        return 0;
    };
    let Some(state) = buffer.as_mut() else {
        return 0;
    };
    if !replace_bytes(&mut state.active, bytes) {
        return 0;
    }
    state.active_version = state.active_version.wrapping_add(1);
    1
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_set_ledger(
    buffer: *mut HermesStreamBuffer,
    data: *const u8,
    len: usize,
) -> i32 {
    let Some(bytes) = input_slice(data, len) else {
        return 0;
    };
    let Some(state) = buffer.as_mut() else {
        return 0;
    };
    if !replace_bytes(&mut state.ledger, bytes) {
        return 0;
    }
    state.ledger_version = state.ledger_version.wrapping_add(1);
    1
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_clear(buffer: *mut HermesStreamBuffer) {
    if let Some(state) = buffer.as_mut() {
        state.active.clear();
        state.ledger.clear();
        state.active_version = state.active_version.wrapping_add(1);
        state.ledger_version = state.ledger_version.wrapping_add(1);
    }
}

/// How many times the active view changed. The wrapper compares it against the
/// version its cached copy was taken at, so an unchanged view is never copied
/// out again.
#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_active_version(
    buffer: *const HermesStreamBuffer,
) -> u64 {
    buffer.as_ref().map_or(0, |state| state.active_version)
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_ledger_version(
    buffer: *const HermesStreamBuffer,
) -> u64 {
    buffer.as_ref().map_or(0, |state| state.ledger_version)
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_active_len(
    buffer: *const HermesStreamBuffer,
) -> usize {
    buffer.as_ref().map_or(0, |state| state.active.len())
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_ledger_len(
    buffer: *const HermesStreamBuffer,
) -> usize {
    buffer.as_ref().map_or(0, |state| state.ledger.len())
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_active_copy(
    buffer: *const HermesStreamBuffer,
    out: *mut u8,
    capacity: usize,
) -> usize {
    buffer
        .as_ref()
        .map_or(0, |state| output_copy(&state.active, out, capacity))
}

#[no_mangle]
pub unsafe extern "C" fn hermes_stream_buffer_ledger_copy(
    buffer: *const HermesStreamBuffer,
    out: *mut u8,
    capacity: usize,
) -> usize {
    buffer
        .as_ref()
        .map_or(0, |state| output_copy(&state.ledger, out, capacity))
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn read_buffer(
        copy: unsafe extern "C" fn(*const HermesStreamBuffer, *mut u8, usize) -> usize,
        state: *const HermesStreamBuffer,
    ) -> Vec<u8> {
        let len = copy(state, ptr::null_mut(), 0);
        let mut bytes = vec![0_u8; len];
        assert_eq!(copy(state, bytes.as_mut_ptr(), bytes.len()), len);
        bytes
    }

    #[test]
    fn append_keeps_active_and_full_ledger() {
        unsafe {
            let state = hermes_stream_buffer_new();
            assert_eq!(hermes_stream_buffer_append(state, b"a".as_ptr(), 1, 1), 1);
            assert_eq!(hermes_stream_buffer_append(state, b"b".as_ptr(), 1, 1), 1);
            assert_eq!(read_buffer(hermes_stream_buffer_active_copy, state), b"ab");
            assert_eq!(read_buffer(hermes_stream_buffer_ledger_copy, state), b"ab");
            hermes_stream_buffer_free(state);
        }
    }

    #[test]
    fn ledger_only_append_leaves_the_active_view_alone() {
        unsafe {
            let state = hermes_stream_buffer_new();
            assert_eq!(hermes_stream_buffer_append(state, b"a".as_ptr(), 1, 1), 1);
            assert_eq!(hermes_stream_buffer_append(state, b"b".as_ptr(), 1, 0), 1);
            assert_eq!(read_buffer(hermes_stream_buffer_active_copy, state), b"a");
            assert_eq!(read_buffer(hermes_stream_buffer_ledger_copy, state), b"ab");
            hermes_stream_buffer_free(state);
        }
    }

    #[test]
    fn versions_move_only_for_the_view_that_changed() {
        unsafe {
            let state = hermes_stream_buffer_new();
            let active_before = hermes_stream_buffer_active_version(state);
            let ledger_before = hermes_stream_buffer_ledger_version(state);
            hermes_stream_buffer_append(state, b"a".as_ptr(), 1, 0);
            assert_eq!(hermes_stream_buffer_active_version(state), active_before);
            assert_ne!(hermes_stream_buffer_ledger_version(state), ledger_before);
            hermes_stream_buffer_set_active(state, b"b".as_ptr(), 1);
            assert_ne!(hermes_stream_buffer_active_version(state), active_before);
            hermes_stream_buffer_free(state);
        }
    }

    #[test]
    fn replacing_active_does_not_rewrite_ledger() {
        unsafe {
            let state = hermes_stream_buffer_new();
            hermes_stream_buffer_append(state, b"full".as_ptr(), 4, 1);
            hermes_stream_buffer_set_active(state, b"tail".as_ptr(), 4);
            assert_eq!(
                read_buffer(hermes_stream_buffer_active_copy, state),
                b"tail"
            );
            assert_eq!(
                read_buffer(hermes_stream_buffer_ledger_copy, state),
                b"full"
            );
            hermes_stream_buffer_free(state);
        }
    }

    #[test]
    fn null_and_empty_inputs_have_defined_results() {
        unsafe {
            let state = hermes_stream_buffer_new();
            assert_eq!(hermes_stream_buffer_append(state, ptr::null(), 0, 1), 1);
            assert_eq!(hermes_stream_buffer_append(state, ptr::null(), 1, 1), 0);
            assert_eq!(
                hermes_stream_buffer_append(ptr::null_mut(), b"x".as_ptr(), 1, 1),
                0
            );
            hermes_stream_buffer_free(ptr::null_mut());
            hermes_stream_buffer_free(state);
        }
    }

    #[test]
    fn copy_reports_required_length_without_writing_past_capacity() {
        unsafe {
            let state = hermes_stream_buffer_new();
            hermes_stream_buffer_append(state, b"abcd".as_ptr(), 4, 1);
            let mut bytes = [b'?'; 2];
            assert_eq!(
                hermes_stream_buffer_active_copy(state, bytes.as_mut_ptr(), bytes.len()),
                4
            );
            assert_eq!(&bytes, b"ab");
            hermes_stream_buffer_free(state);
        }
    }
}
