//! Bounded output capture and hardened child-environment construction.

use std::collections::{BTreeMap, VecDeque};
use std::env;

/// Marker inserted between the retained head and tail of truncated output.
pub const TRUNCATION_MARKER: &str = "[... truncated ...]";

/// Environment variables that may be inherited by child processes.
///
/// The list is intentionally an allowlist: secrets, loader hooks, shell startup
/// hooks, proxy credentials, and other security-sensitive variables are never
/// inherited implicitly.
const INHERITABLE_ENV_KEYS: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LANGUAGE",
    "TMPDIR",
    "TZ",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_NUMERIC",
    "LC_TIME",
    "LC_COLLATE",
    "LC_MONETARY",
];

/// Loader and shell-hook variables that must never reach a child process, even
/// when supplied as explicit overrides. Comparisons are case-insensitive, and
/// every `DYLD_*` name is rejected.
const BLOCKED_ENV_KEYS: &[&str] = &[
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "BASH_ENV",
    "ENV",
    "GIT_EXTERNAL_DIFF",
    "GIT_SSH_COMMAND",
    "GIT_EXEC_PATH",
    "PROMPT_COMMAND",
    "IFS",
    "NODE_OPTIONS",
    "PYTHONPATH",
    "PERL5OPT",
    "RUBYOPT",
];

/// Capture at most `max_bytes` of `bytes` with a clean head-and-tail split.
///
/// Output is decoded as UTF-8 with replacement characters. When the input
/// exceeds `max_bytes`, a [`TRUNCATION_MARKER`] is inserted between the retained
/// head and tail. The split never cuts a UTF-8 code point in half.
pub fn capture_bounded(bytes: &[u8], max_bytes: usize) -> (String, bool) {
    if bytes.len() <= max_bytes {
        return (String::from_utf8_lossy(bytes).into_owned(), false);
    }

    let head_capacity = max_bytes / 2;
    let tail_capacity = max_bytes.saturating_sub(head_capacity);
    let head_end = head_capacity.min(bytes.len());
    let tail_start = bytes.len().saturating_sub(tail_capacity);
    let head = trimmed_prefix(&bytes[..head_end]);
    let tail = trimmed_suffix(&bytes[tail_start..]);
    let captured = format!("{head}{TRUNCATION_MARKER}{tail}");
    (captured, true)
}

/// Build the environment for a child process.
///
/// Only a small allowlist of non-secret host variables is inherited. Explicit
/// entries from `extra` are honored unless they name a loader or shell-hook
/// variable in `BLOCKED_ENV_KEYS` or start with `DYLD_`; blocked entries are
/// dropped even when the caller supplies them directly. Accepted overrides
/// replace inherited values. Embedded NUL bytes are removed from both keys and
/// values so invalid environment entries cannot reach `exec`.
pub fn build_clean_env(extra: &BTreeMap<String, String>) -> Vec<(String, String)> {
    let mut env_map = BTreeMap::new();

    for key in INHERITABLE_ENV_KEYS {
        if let Some(value) = env::var_os(key) {
            env_map.insert((*key).to_owned(), strip_nuls(&value.to_string_lossy()));
        }
    }

    for (key, value) in extra {
        let clean_key = strip_nuls(key);
        if clean_key.is_empty() || clean_key.contains('=') || is_blocked_env_key(&clean_key) {
            continue;
        }
        env_map.insert(clean_key, strip_nuls(value));
    }

    env_map.into_iter().collect()
}

fn is_blocked_env_key(key: &str) -> bool {
    let has_dyld_prefix = key
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("DYLD_"));
    has_dyld_prefix
        || BLOCKED_ENV_KEYS
            .iter()
            .any(|blocked| key.eq_ignore_ascii_case(blocked))
}

fn strip_nuls(value: &str) -> String {
    value.replace('\0', "")
}

/// Internal bounded head-and-tail byte buffer used by stream readers.
#[derive(Debug)]
pub(crate) struct BoundedBuffer {
    head_capacity: usize,
    tail_capacity: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    truncated: bool,
}

impl BoundedBuffer {
    pub(crate) fn new(max_bytes: usize) -> Self {
        let head_capacity = max_bytes / 2;
        Self {
            head_capacity,
            tail_capacity: max_bytes.saturating_sub(head_capacity),
            head: Vec::new(),
            tail: VecDeque::new(),
            truncated: false,
        }
    }

    pub(crate) fn push(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }

        let mut rest = bytes;
        let head_remaining = self.head_capacity.saturating_sub(self.head.len());
        if head_remaining > 0 {
            let take = head_remaining.min(rest.len());
            self.head.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
        }

        if rest.is_empty() {
            return;
        }
        if self.tail_capacity == 0 {
            self.truncated = true;
            return;
        }

        if rest.len() >= self.tail_capacity {
            let overflow = rest.len() > self.tail_capacity;
            if !self.tail.is_empty() || overflow {
                self.truncated = true;
            }
            self.tail.clear();
            let start = rest.len() - self.tail_capacity;
            self.tail.extend(rest[start..].iter().copied());
        } else {
            if self.tail.len() + rest.len() > self.tail_capacity {
                self.truncated = true;
            }
            self.tail.extend(rest.iter().copied());
            while self.tail.len() > self.tail_capacity {
                self.tail.pop_front();
            }
        }
    }

    pub(crate) fn is_truncated(&self) -> bool {
        self.truncated
    }

    pub(crate) fn finish(&self) -> String {
        if self.truncated {
            let head_bytes = trimmed_prefix(&self.head);
            let tail_bytes: Vec<u8> = self.tail.iter().copied().collect();
            let tail = trimmed_suffix(&tail_bytes);
            format!("{head_bytes}{TRUNCATION_MARKER}{tail}")
        } else {
            let mut raw = Vec::with_capacity(self.head.len() + self.tail.len());
            raw.extend_from_slice(&self.head);
            raw.extend(self.tail.iter().copied());
            String::from_utf8_lossy(&raw).into_owned()
        }
    }
}

fn trimmed_prefix(bytes: &[u8]) -> String {
    let clean = trim_incomplete_utf8_suffix(bytes);
    String::from_utf8_lossy(clean).into_owned()
}

fn trimmed_suffix(bytes: &[u8]) -> String {
    let clean = trim_leading_continuations(bytes);
    String::from_utf8_lossy(clean).into_owned()
}

/// Drop a trailing incomplete UTF-8 sequence so a byte-budget cutoff does not
/// manufacture a replacement character.
fn trim_incomplete_utf8_suffix(bytes: &[u8]) -> &[u8] {
    let len = bytes.len();
    if len == 0 {
        return bytes;
    }
    let search_start = len.saturating_sub(4);
    for index in (search_start..len).rev() {
        let Some(&byte) = bytes.get(index) else {
            continue;
        };
        if byte & 0b1100_0000 == 0b1000_0000 {
            continue;
        }
        let expected = utf8_sequence_len(byte);
        if expected == 0 {
            return bytes;
        }
        if index + expected > len {
            return bytes.get(..index).unwrap_or_default();
        }
        return bytes;
    }
    bytes
}

/// Drop leading continuation bytes produced by starting a slice in the middle
/// of a UTF-8 code point.
fn trim_leading_continuations(bytes: &[u8]) -> &[u8] {
    let first_non_continuation = bytes
        .iter()
        .position(|byte| byte & 0b1100_0000 != 0b1000_0000)
        .unwrap_or(bytes.len());
    bytes.get(first_non_continuation..).unwrap_or_default()
}

const fn utf8_sequence_len(first_byte: u8) -> usize {
    match first_byte {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 0,
    }
}
