#![forbid(unsafe_code)]

//! Decoding for systemd manager environments and application of `UnsetEnvironment=`.

use std::collections::BTreeMap;

use crate::{HermesError, HermesResult};

/// Maximum byte length accepted for either systemd environment property.
pub const MAX_SYSTEMD_ENV_BYTES: usize = 256 * 1024;

/// Maximum number of non-empty manager-environment entries or `UnsetEnvironment=` items accepted.
pub const MAX_SYSTEMD_ENV_ENTRIES: usize = 4_096;

fn validation(message: impl Into<String>) -> HermesError {
    HermesError::Validation(message.into())
}

fn invalid_posix_quoting(key: &str) -> HermesError {
    validation(format!(
        "the manager environment value of {key:?} is not systemd's $'...' quoting"
    ))
}

const fn c_escape_byte(byte: u8) -> Option<u8> {
    match byte {
        b'a' => Some(0x07),
        b'b' => Some(0x08),
        b'f' => Some(0x0c),
        b'n' => Some(b'\n'),
        b'r' => Some(b'\r'),
        b't' => Some(b'\t'),
        b'v' => Some(0x0b),
        b'\\' => Some(b'\\'),
        b'\'' => Some(b'\''),
        _ => None,
    }
}

fn three_digit_octal_byte(digits: &[u8]) -> Option<u8> {
    let [first, second, third]: [u8; 3] = digits.try_into().ok()?;
    if !(b'0'..=b'3').contains(&first)
        || !(b'0'..=b'7').contains(&second)
        || !(b'0'..=b'7').contains(&third)
    {
        return None;
    }
    Some((first - b'0') * 64 + (second - b'0') * 8 + (third - b'0'))
}

fn decode_posix_quoted(key: &str, val: &str) -> HermesResult<String> {
    let bytes = val.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len().saturating_sub(3));
    let mut index = 2;

    while index < bytes.len() {
        match bytes[index] {
            b'\'' => {
                if index + 1 != bytes.len() {
                    return Err(invalid_posix_quoting(key));
                }
                return String::from_utf8(decoded).map_err(|_| {
                    validation(format!(
                        "the manager environment value of {key:?} is not valid UTF-8"
                    ))
                });
            }
            b'\\' => {
                if let Some(escape) = bytes.get(index + 1).copied().and_then(c_escape_byte) {
                    decoded.push(escape);
                    index += 2;
                } else if let Some(octal) = bytes
                    .get(index + 1..index + 4)
                    .and_then(three_digit_octal_byte)
                {
                    decoded.push(octal);
                    index += 4;
                } else {
                    return Err(invalid_posix_quoting(key));
                }
            }
            byte => {
                decoded.push(byte);
                index += 1;
            }
        }
    }

    Err(invalid_posix_quoting(key))
}

/// Parses newline-delimited `systemctl show-environment` output.
///
/// Only LF separates entries. Values beginning with `$'` must use systemd's complete POSIX
/// `SHELL_ESCAPE_POSIX` grammar and decode to UTF-8. Backslashes and single quotes in any other
/// value are rejected. Diagnostics include the key but never the value.
pub fn parse_systemd_manager_environment(raw: &str) -> HermesResult<BTreeMap<String, String>> {
    if raw.len() > MAX_SYSTEMD_ENV_BYTES {
        return Err(validation(format!(
            "the manager environment exceeds the {MAX_SYSTEMD_ENV_BYTES} byte limit"
        )));
    }

    let mut result = BTreeMap::new();
    let mut entries = 0;
    for line in raw.split('\n') {
        if line.is_empty() {
            continue;
        }
        entries += 1;
        if entries > MAX_SYSTEMD_ENV_ENTRIES {
            return Err(validation(format!(
                "the manager environment exceeds the {MAX_SYSTEMD_ENV_ENTRIES} entry limit"
            )));
        }
        let Some((key, val)) = line.split_once('=') else {
            return Err(validation("a manager environment entry has no ="));
        };
        if key.is_empty() {
            return Err(validation("a manager environment entry has no ="));
        }

        let decoded = if val.starts_with("$'") {
            decode_posix_quoted(key, val)?
        } else if val.contains('\\') || val.contains('\'') {
            return Err(validation(format!(
                "the manager environment value of {key:?} has a backslash or quote outside $'...'"
            )));
        } else {
            val.to_owned()
        };
        result.insert(key.to_owned(), decoded);
    }
    Ok(result)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum UnsetState {
    Unquoted,
    SingleQuoted,
    DoubleQuoted,
}

fn bare_unset_backslash() -> HermesError {
    validation("the unset environment value ends with a bare backslash")
}

fn tokenize_unset_environment(raw: &str) -> HermesResult<Vec<String>> {
    let mut items = Vec::new();
    let mut item = String::new();
    let mut item_started = false;
    let mut state = UnsetState::Unquoted;
    let mut characters = raw.chars();

    while let Some(character) = characters.next() {
        match state {
            UnsetState::SingleQuoted => {
                if character == '\'' {
                    state = UnsetState::Unquoted;
                } else {
                    item.push(character);
                }
            }
            UnsetState::DoubleQuoted => match character {
                '"' => state = UnsetState::Unquoted,
                '\\' => match characters.next() {
                    Some(escaped @ ('"' | '\\')) => item.push(escaped),
                    Some(other) => {
                        item.push('\\');
                        item.push(other);
                    }
                    None => return Err(bare_unset_backslash()),
                },
                _ => item.push(character),
            },
            UnsetState::Unquoted => match character {
                ' ' | '\t' | '\r' | '\n' => {
                    if item_started {
                        if items.len() >= MAX_SYSTEMD_ENV_ENTRIES {
                            return Err(validation(format!(
                                "the unset environment exceeds the {MAX_SYSTEMD_ENV_ENTRIES} entry limit"
                            )));
                        }
                        items.push(std::mem::take(&mut item));
                        item_started = false;
                    }
                }
                '\'' => {
                    state = UnsetState::SingleQuoted;
                    item_started = true;
                }
                '"' => {
                    state = UnsetState::DoubleQuoted;
                    item_started = true;
                }
                '\\' => {
                    let Some(escaped) = characters.next() else {
                        return Err(bare_unset_backslash());
                    };
                    item.push(escaped);
                    item_started = true;
                }
                _ => {
                    item.push(character);
                    item_started = true;
                }
            },
        }
    }

    if state != UnsetState::Unquoted {
        return Err(validation(
            "the unset environment value has an unterminated quote",
        ));
    }
    if item_started {
        if items.len() >= MAX_SYSTEMD_ENV_ENTRIES {
            return Err(validation(format!(
                "the unset environment exceeds the {MAX_SYSTEMD_ENV_ENTRIES} entry limit"
            )));
        }
        items.push(item);
    }
    Ok(items)
}

/// Applies a systemd `UnsetEnvironment=` value to an environment map.
///
/// Items use POSIX quoting and backslash tokenization. A bare `NAME` removes that variable;
/// `NAME=VALUE` removes it only when its current value equals `VALUE`.
pub fn apply_systemd_unset_environment(
    env: &mut BTreeMap<String, String>,
    raw: &str,
) -> HermesResult<()> {
    if raw.len() > MAX_SYSTEMD_ENV_BYTES {
        return Err(validation(format!(
            "the unset environment exceeds the {MAX_SYSTEMD_ENV_BYTES} byte limit"
        )));
    }

    for item in tokenize_unset_environment(raw)? {
        if let Some((key, expected_val)) = item.split_once('=') {
            if env.get(key).is_some_and(|current| current == expected_val) {
                env.remove(key);
            }
        } else {
            env.remove(&item);
        }
    }
    Ok(())
}
