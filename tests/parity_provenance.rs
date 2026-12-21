#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Validates parity fixture provenance metadata and filesystem hygiene.

use std::collections::BTreeSet;
use std::error::Error;
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};

const MIN_FIXTURES: usize = 28;
const EXACT_UPSTREAM_SHA_CHARS: usize = 40;
const MIN_DISTINCT_SHA_HEX_DIGITS: usize = 4;
const MIN_DERIVATION_CHARS: usize = 10;
const MAX_DERIVATION_CHARS: usize = 240;
const MIN_DISTINCT_DERIVATION_WORDS: usize = 3;
const MIN_MEANINGFUL_WORD_CHARS: usize = 3;
const MAX_FIXTURE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_UPSTREAM_PATH_BYTES: usize = 1024;

const SHA_REPETITION_UNIT_CHARS: &[usize] = &[1, 2, 4, 5, 8, 10, 20];

const LOCAL_PATH_PREFIXES: &[&str] = &[
    "crates/",
    "home/",
    "knowledge/",
    "ops/",
    "secrets/",
    "target/",
    "tests/",
    "tmp/",
    "workspace/",
    "worktrees/",
];

const LOCAL_PATH_COMPONENTS: &[&str] = &[".git", "node_modules", "target", "worktrees"];

const PLACEHOLDER_PATH_WORDS: &[&str] = &[
    "placeholder",
    "todo",
    "tbd",
    "fixme",
    "xxx",
    "unknown",
    "none",
    "n/a",
    "example",
    "dummy",
    "fake",
    "stub",
];

const PLACEHOLDER_DERIVATION_WORDS: &[&str] = &[
    "todo",
    "tbd",
    "fixme",
    "placeholder",
    "xxx",
    "unknown",
    "n/a",
    "lorem",
    "dummy",
];

const BANNED_DERIVATION_MARKERS: &[&str] = &[
    "agent",
    "card",
    "confidential",
    "finding",
    "internal",
    "model",
    "private",
    "proprietary",
    "scanner",
    "tool",
];

fn collect_json_fixtures(root: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let root_type = fs::symlink_metadata(root)?.file_type();
    assert!(
        !root_type.is_symlink(),
        "{} must not be a symlink",
        root.display()
    );
    assert!(root_type.is_dir(), "{} must be a directory", root.display());

    let mut fixtures = Vec::new();
    let mut pending_directories = vec![root.to_path_buf()];

    while let Some(directory) = pending_directories.pop() {
        let mut entries = fs::read_dir(&directory)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(std::fs::DirEntry::file_name);

        for entry in entries {
            let path = entry.path();
            let file_type = entry.file_type()?;
            assert!(
                !file_type.is_symlink(),
                "{} must not be a symlink",
                path.display()
            );

            if file_type.is_dir() {
                pending_directories.push(path);
                continue;
            }

            assert!(
                file_type.is_file(),
                "{} must be a regular file",
                path.display()
            );
            let metadata = entry.metadata()?;
            assert!(
                metadata.len() <= MAX_FIXTURE_BYTES,
                "{} exceeds the {} byte fixture limit",
                path.display(),
                MAX_FIXTURE_BYTES
            );

            if path.extension() == Some(OsStr::new("json")) {
                fixtures.push(path);
            }
        }
    }

    fixtures.sort();
    Ok(fixtures)
}

fn collect_top_level_json_fixtures(root: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let mut fixtures = collect_json_fixtures(root)?;
    fixtures.retain(|path| path.parent() == Some(root));
    Ok(fixtures)
}

fn count_fixture_cases(path: &Path) -> Result<usize, Box<dyn Error>> {
    let value: Value = serde_json::from_slice(&fs::read(path)?)?;
    let Some(object) = value.as_object() else {
        panic!("{} must contain a JSON object", path.display());
    };
    match object.get("cases") {
        Some(Value::Array(cases)) => Ok(cases.len()),
        Some(_) => panic!("{} cases must be an array when present", path.display()),
        None => Ok(0),
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct StatusCounts {
    rows: usize,
    verified: usize,
    ported: usize,
    diverged: usize,
    todo: usize,
}

fn parse_usize(digits: &str, label: &str) -> usize {
    assert!(!digits.is_empty(), "{label} must be a decimal integer");
    digits
        .parse::<usize>()
        .unwrap_or_else(|error| panic!("{label} is not a valid count: {error}"))
}

fn parse_leading_count(text: &str, label: &str) -> usize {
    let text = text.trim_start();
    let end = text
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(text.len());
    parse_usize(&text[..end], label)
}

fn parse_count_before(text: &str, marker: &str, label: &str) -> usize {
    let Some((prefix, _)) = text.split_once(marker) else {
        panic!("{label}: missing {marker:?}");
    };
    let prefix =
        prefix.trim_end_matches(|character: char| character.is_whitespace() || character == '*');
    let start = prefix
        .rfind(|character: char| !character.is_ascii_digit())
        .map_or(0, |index| index + 1);
    parse_usize(&prefix[start..], label)
}

fn parse_status_field(field: Option<&str>, expected: &str) -> usize {
    let Some(field) = field else {
        panic!("PARITY.md status counts is missing the {expected} field");
    };
    let mut tokens = field.split_whitespace();
    let Some(count) = tokens.next() else {
        panic!("PARITY.md status counts is missing the {expected} count");
    };
    let Some(label) = tokens.next() else {
        panic!("PARITY.md status counts is missing the {expected} label");
    };
    assert_eq!(label, expected, "PARITY.md status counts label mismatch");
    assert!(
        tokens.next().is_none(),
        "PARITY.md status counts has trailing fields for {expected}"
    );
    parse_usize(count, &format!("PARITY.md {expected} count"))
}

fn parse_status_counts_header(parity: &str) -> StatusCounts {
    let mut matching_lines = parity
        .lines()
        .filter(|line| line.contains("**Status counts ("));
    let Some(line) = matching_lines.next() else {
        panic!("PARITY.md is missing its status-counts header");
    };
    assert!(
        matching_lines.next().is_none(),
        "PARITY.md must contain exactly one status-counts header"
    );

    let Some((_, rest)) = line.split_once("**Status counts (") else {
        panic!("PARITY.md status-counts header has an invalid prefix");
    };
    let Some((rows, rest)) = rest.split_once(" rows):**") else {
        panic!("PARITY.md status-counts header is missing its row count");
    };
    let rows = parse_usize(rows.trim(), "PARITY.md status table row count");
    let rest = rest.trim().trim_end_matches('.').replace('`', "");
    let mut fields = rest.split(',');

    let verified = parse_status_field(fields.next(), "verified");
    let ported = parse_status_field(fields.next(), "ported");
    let diverged = parse_status_field(fields.next(), "diverged");
    let todo = parse_status_field(fields.next(), "todo");
    assert!(
        fields.next().is_none(),
        "PARITY.md status counts has unexpected trailing fields"
    );

    let counts = StatusCounts {
        rows,
        verified,
        ported,
        diverged,
        todo,
    };
    assert_eq!(
        counts.rows,
        counts.verified + counts.ported + counts.diverged + counts.todo,
        "PARITY.md status-counts header row total must equal its status counts"
    );
    counts
}

fn parse_status_table(parity: &str) -> StatusCounts {
    const HEADER: &str = "| Upstream feature | Rust location | Status | Test / evidence |";
    const INVENTORY_HEADING: &str = "## Script-derived upstream inventory";

    let Some((_, body)) = parity.split_once(HEADER) else {
        panic!("PARITY.md is missing its status table header");
    };
    let body = match body.split_once(INVENTORY_HEADING) {
        Some((table, _)) => table,
        None => body,
    };

    let mut counts = StatusCounts::default();
    for line in body.lines() {
        let line = line.trim();
        if !line.starts_with('|') || line.starts_with("|---") {
            continue;
        }
        let Some(row) = line.strip_prefix('|').and_then(|row| row.strip_suffix('|')) else {
            panic!("PARITY.md status table has a malformed row: {line:?}");
        };
        let mut cells = row.split('|').map(str::trim);
        let _feature = cells.next();
        let _location = cells.next();
        let Some(status) = cells.next() else {
            panic!("PARITY.md status table row is missing its status: {line:?}");
        };
        let Some(_evidence) = cells.next() else {
            panic!("PARITY.md status table row is missing its evidence cell: {line:?}");
        };

        match status {
            "verified" => counts.verified += 1,
            "ported" => counts.ported += 1,
            "diverged" => counts.diverged += 1,
            "todo" => counts.todo += 1,
            other => panic!("PARITY.md status table has an unknown status: {other:?}"),
        }
        counts.rows += 1;
    }

    assert!(counts.rows > 0, "PARITY.md status table has no rows");
    counts
}

fn required_str<'a>(object: &'a Map<String, Value>, field: &str, path: &Path) -> &'a str {
    match object.get(field).and_then(Value::as_str) {
        Some(value) => value,
        None => panic!(
            "{} must contain a string field named {field}",
            path.display()
        ),
    }
}

fn required_array<'a>(object: &'a Map<String, Value>, field: &str, path: &Path) -> &'a [Value] {
    match object.get(field).and_then(Value::as_array) {
        Some(value) => value.as_slice(),
        None => panic!(
            "{} must contain an array field named {field}",
            path.display()
        ),
    }
}

fn validate_upstream_sha(sha: &str, path: &Path) {
    assert!(
        is_valid_upstream_sha(sha),
        "{} upstream_sha must be exactly {EXACT_UPSTREAM_SHA_CHARS} lowercase hex characters with at least {MIN_DISTINCT_SHA_HEX_DIGITS} distinct digits and no degenerate placeholder pattern",
        path.display()
    );
}

fn is_valid_upstream_sha(sha: &str) -> bool {
    sha.len() == EXACT_UPSTREAM_SHA_CHARS
        && sha
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        && distinct_hex_digit_count(sha) >= MIN_DISTINCT_SHA_HEX_DIGITS
        && !is_repeated_short_unit(sha)
}

fn distinct_hex_digit_count(sha: &str) -> usize {
    let mut seen = 0u32;
    for byte in sha.bytes() {
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => continue,
        };
        seen |= 1u32 << digit;
    }
    seen.count_ones() as usize
}

fn is_repeated_short_unit(sha: &str) -> bool {
    SHA_REPETITION_UNIT_CHARS.iter().any(|unit| {
        let unit = *unit;
        unit <= sha.len()
            && sha.len().is_multiple_of(unit)
            && sha
                .get(..unit)
                .is_some_and(|prefix| prefix.repeat(sha.len() / unit) == sha)
    })
}

fn validate_upstream_paths(object: &Map<String, Value>, path: &Path) {
    let values = required_array(object, "upstream_paths", path);
    assert!(
        !values.is_empty(),
        "{} upstream_paths must not be empty",
        path.display()
    );

    let mut seen = BTreeSet::new();
    for (index, value) in values.iter().enumerate() {
        let Some(upstream_path) = value.as_str() else {
            panic!(
                "{} upstream_paths[{index}] must be a string",
                path.display()
            );
        };
        assert!(
            is_safe_upstream_path(upstream_path),
            "{} upstream_paths[{index}] is not a safe relative upstream path: {upstream_path:?}",
            path.display()
        );
        assert!(
            seen.insert(upstream_path),
            "{} upstream_paths[{index}] duplicates {upstream_path:?}",
            path.display()
        );
    }
}

fn is_safe_upstream_path(value: &str) -> bool {
    if value.is_empty()
        || value.len() > MAX_UPSTREAM_PATH_BYTES
        || value.starts_with('/')
        || value.starts_with('~')
        || value.ends_with('/')
        || value.contains('\\')
        || value.contains(':')
        || value.contains('%')
        || value.contains('\0')
        || value.chars().any(char::is_control)
        || value.chars().any(char::is_whitespace)
        || value.split('/').any(str::is_empty)
        || !has_file_extension(value)
        || contains_placeholder_segment(value)
    {
        return false;
    }

    let components = Path::new(value).components();
    let mut has_normal_component = false;
    for component in components {
        if !matches!(component, Component::Normal(_)) {
            return false;
        }
        has_normal_component = true;
    }

    if !has_normal_component
        || (LOCAL_PATH_PREFIXES
            .iter()
            .any(|prefix| value.starts_with(prefix))
            && !value.starts_with("tests/hermes_cli/"))
    {
        return false;
    }

    !value
        .split('/')
        .any(|component| LOCAL_PATH_COMPONENTS.contains(&component))
}

fn has_file_extension(value: &str) -> bool {
    Path::new(value)
        .extension()
        .is_some_and(|extension| !extension.is_empty())
}

fn contains_placeholder_segment(value: &str) -> bool {
    value.split('/').any(segment_carries_placeholder_word)
}

fn segment_carries_placeholder_word(segment: &str) -> bool {
    segment
        .to_ascii_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric())
        .any(|token| PLACEHOLDER_PATH_WORDS.contains(&token))
}

fn validate_derivation(derivation: &str, path: &Path) {
    let character_count = derivation.chars().count();
    assert!(
        (MIN_DERIVATION_CHARS..=MAX_DERIVATION_CHARS).contains(&character_count),
        "{} derivation must contain {MIN_DERIVATION_CHARS}..={MAX_DERIVATION_CHARS} characters",
        path.display()
    );
    assert_eq!(
        derivation.trim(),
        derivation,
        "{} derivation must not have surrounding whitespace",
        path.display()
    );
    assert!(
        !derivation.chars().any(char::is_control),
        "{} derivation must not contain control characters",
        path.display()
    );
    assert!(
        !contains_placeholder_word(derivation),
        "{} derivation must not contain a placeholder word",
        path.display()
    );
    assert!(
        distinct_meaningful_word_count(derivation) >= MIN_DISTINCT_DERIVATION_WORDS,
        "{} derivation must contain at least {MIN_DISTINCT_DERIVATION_WORDS} distinct meaningful words",
        path.display()
    );
    assert!(
        !derivation.contains("://") && !derivation.contains('/') && !derivation.contains('\\'),
        "{} derivation must not contain a URL or path",
        path.display()
    );
    assert!(
        !derivation
            .split_whitespace()
            .any(looks_like_tracking_identifier),
        "{} derivation must not contain a tracking identifier",
        path.display()
    );

    let lowercase = derivation.to_ascii_lowercase();
    for marker in BANNED_DERIVATION_MARKERS {
        assert!(
            !lowercase.contains(marker),
            "{} derivation contains a disallowed marker",
            path.display()
        );
    }
}

fn contains_placeholder_word(derivation: &str) -> bool {
    let lowercase = derivation.to_ascii_lowercase();
    PLACEHOLDER_DERIVATION_WORDS
        .iter()
        .any(|word| contains_whole_word(&lowercase, word))
}

fn contains_whole_word(lowercase: &str, word: &str) -> bool {
    let mut search_from = 0;
    while let Some(offset) = lowercase[search_from..].find(word) {
        let start = search_from + offset;
        let end = start + word.len();
        let boundary_before = start == 0 || !is_word_byte(lowercase.as_bytes()[start - 1]);
        let boundary_after = end == lowercase.len() || !is_word_byte(lowercase.as_bytes()[end]);
        if boundary_before && boundary_after {
            return true;
        }
        search_from = start + 1;
    }
    false
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
}

fn distinct_meaningful_word_count(derivation: &str) -> usize {
    derivation
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| word.len() >= MIN_MEANINGFUL_WORD_CHARS)
        .map(str::to_ascii_lowercase)
        .filter(|word| !PLACEHOLDER_DERIVATION_WORDS.contains(&word.as_str()))
        .collect::<BTreeSet<_>>()
        .len()
}

fn looks_like_tracking_identifier(token: &str) -> bool {
    let mut separator_count = 0;
    let mut has_digit = false;

    for character in token.chars() {
        if matches!(character, '-' | '_') {
            separator_count += 1;
        }
        has_digit |= character.is_ascii_digit();
    }

    separator_count >= 2 && has_digit
}

#[test]
fn parity_counts_match_tree() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let parity = fs::read_to_string(root.join("PARITY.md"))?;

    let header_counts = parse_status_counts_header(&parity);
    let table_counts = parse_status_table(&parity);
    assert_eq!(
        header_counts, table_counts,
        "PARITY.md status-counts header must match its status table rows"
    );
    assert_eq!(
        header_counts.rows,
        header_counts.verified + header_counts.ported + header_counts.diverged + header_counts.todo,
        "PARITY.md status-counts header row total must equal its status counts"
    );

    let fixture_root = root.join("tests").join("parity");
    let fixtures = collect_top_level_json_fixtures(&fixture_root)?;
    let mut total_case_count = 0;
    for path in &fixtures {
        total_case_count += count_fixture_cases(path)?;
    }
    let computed_counts = (fixtures.len(), total_case_count);

    let parity_summary = (
        parse_count_before(
            &parity,
            "** checked-in fixture families",
            "PARITY.md fixture family count",
        ),
        parse_count_before(
            &parity,
            " cases**; each count below",
            "PARITY.md total case count",
        ),
    );
    assert_eq!(
        parity_summary, computed_counts,
        "PARITY.md fixture summary must match the JSON fixture tree"
    );

    let Some((_, parity_footer)) = parity.split_once("golden fixture families number ") else {
        panic!("PARITY.md is missing its fixture-family footer summary");
    };
    let parity_footer_counts = (
        parse_leading_count(parity_footer, "PARITY.md footer fixture family count"),
        parse_count_before(
            parity_footer,
            " cases; each family",
            "PARITY.md footer total case count",
        ),
    );
    assert_eq!(
        parity_footer_counts, computed_counts,
        "PARITY.md fixture footer must match the JSON fixture tree"
    );

    let readme_path = fixture_root.join("README.md");
    if readme_path.is_file() {
        let readme = fs::read_to_string(readme_path)?;
        let readme_counts = (
            parse_count_before(
                &readme,
                " checked-in fixture families",
                "tests/parity/README.md fixture family count",
            ),
            parse_count_before(
                &readme,
                " cases;",
                "tests/parity/README.md total case count",
            ),
        );
        assert_eq!(
            readme_counts, computed_counts,
            "tests/parity/README.md fixture counts must match the JSON fixture tree"
        );
    }

    Ok(())
}

#[test]
fn parity_fixtures_record_verified_provenance() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("parity");
    let fixtures = collect_json_fixtures(&root)?;
    assert!(
        fixtures.len() >= MIN_FIXTURES,
        "expected at least {MIN_FIXTURES} JSON fixtures, found {}",
        fixtures.len()
    );

    for path in fixtures {
        let bytes = fs::read(&path)?;
        let value: Value = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(error) => panic!("{} is not valid JSON: {error}", path.display()),
        };
        let Some(object) = value.as_object() else {
            panic!("{} must contain a JSON object", path.display());
        };

        validate_upstream_sha(required_str(object, "upstream_sha", &path), &path);
        validate_upstream_paths(object, &path);
        validate_derivation(required_str(object, "derivation", &path), &path);

        let Some(file_stem) = path.file_stem().and_then(OsStr::to_str) else {
            panic!("{} must have a UTF-8 file stem", path.display());
        };
        assert_eq!(
            required_str(object, "family", &path),
            file_stem,
            "{} family must match its file stem",
            path.display()
        );
        assert!(
            !required_str(object, "description", &path).trim().is_empty(),
            "{} description must not be empty",
            path.display()
        );
    }

    Ok(())
}

#[test]
fn truncated_upstream_sha_is_rejected() {
    assert!(!is_valid_upstream_sha("0123456789ab"));
    assert!(!is_valid_upstream_sha(
        "0123456789abcdef0123456789abcdef0123456789abcd"
    ));
}

#[test]
#[should_panic(expected = "upstream_sha must be exactly")]
fn validate_upstream_sha_rejects_truncated_sha() {
    validate_upstream_sha("0123456789ab", Path::new("synthetic.json"));
}

#[test]
fn degenerate_upstream_sha_is_rejected() {
    assert!(!is_valid_upstream_sha(
        &"0".repeat(EXACT_UPSTREAM_SHA_CHARS)
    ));
    assert!(!is_valid_upstream_sha(
        &"f".repeat(EXACT_UPSTREAM_SHA_CHARS)
    ));
    assert!(!is_valid_upstream_sha(&"deadbeef".repeat(5)));
    assert!(!is_valid_upstream_sha(&"12345678".repeat(5)));
    assert!(!is_valid_upstream_sha(&"1234".repeat(10)));
    assert!(!is_valid_upstream_sha(&"ab".repeat(20)));
    assert!(is_valid_upstream_sha(
        "0123456789abcdef0123456789abcdef01234567"
    ));
}

#[test]
fn placeholder_upstream_path_is_rejected() {
    assert!(!is_safe_upstream_path("placeholder"));
    assert!(!is_safe_upstream_path("docs/placeholder.py"));
    assert!(!is_safe_upstream_path("src/TODO.md"));
    assert!(!is_safe_upstream_path("notes/fixme_notes.py"));
    assert!(!is_safe_upstream_path("misc/dummy_fixture.py"));
    assert!(is_safe_upstream_path("gateway/media_policy.py"));
}

#[test]
fn hermes_cli_test_paths_are_allowed_but_other_test_paths_are_rejected() {
    let mut object = Map::new();
    object.insert(
        "upstream_paths".to_owned(),
        Value::Array(vec![Value::String(
            "tests/hermes_cli/test_gateway_runtime_service_identity.py".to_owned(),
        )]),
    );
    validate_upstream_paths(&object, Path::new("synthetic.json"));
    assert!(is_safe_upstream_path(
        "tests/hermes_cli/test_gateway_runtime_service_identity.py"
    ));
    assert!(!is_safe_upstream_path("tests/parity/foo.py"));
    assert!(!is_safe_upstream_path("tests/other/foo.py"));
}

#[test]
#[should_panic(expected = "is not a safe relative upstream path")]
fn validate_upstream_paths_rejects_placeholder_path() {
    let mut object = Map::new();
    object.insert(
        "upstream_paths".to_owned(),
        Value::Array(vec![Value::String("placeholder".to_owned())]),
    );
    validate_upstream_paths(&object, Path::new("synthetic.json"));
}

#[test]
fn traversal_and_absolute_upstream_paths_are_rejected() {
    assert!(!is_safe_upstream_path("../foo.py"));
    assert!(!is_safe_upstream_path("gateway/../../etc/foo.py"));
    assert!(!is_safe_upstream_path("/etc/passwd"));
    assert!(!is_safe_upstream_path("~/foo.py"));
}

#[test]
#[should_panic(expected = "upstream_paths must not be empty")]
fn empty_upstream_paths_array_is_rejected() {
    let mut object = Map::new();
    object.insert("upstream_paths".to_owned(), Value::Array(Vec::new()));
    validate_upstream_paths(&object, Path::new("synthetic.json"));
}

#[test]
#[should_panic(expected = "must contain an array field named upstream_paths")]
fn missing_upstream_paths_field_is_rejected() {
    let object = Map::new();
    validate_upstream_paths(&object, Path::new("synthetic.json"));
}

#[test]
#[should_panic(expected = "must contain a string field named upstream_sha")]
fn missing_upstream_sha_field_is_rejected() {
    let object = Map::new();
    required_str(&object, "upstream_sha", Path::new("synthetic.json"));
}

#[test]
#[should_panic(expected = "must contain a string field named derivation")]
fn missing_derivation_field_is_rejected() {
    let object = Map::new();
    required_str(&object, "derivation", Path::new("synthetic.json"));
}

#[test]
fn placeholder_derivation_is_rejected() {
    assert!(contains_placeholder_word("todo todo todo todo"));
    assert!(contains_placeholder_word("Derived from TBD notes"));
    assert!(contains_placeholder_word("fixme: revisit later"));
    assert!(distinct_meaningful_word_count("todo todo todo todo") < MIN_DISTINCT_DERIVATION_WORDS);
    assert!(distinct_meaningful_word_count("and and and and and") < MIN_DISTINCT_DERIVATION_WORDS);
    assert!(distinct_meaningful_word_count("run lab core") >= MIN_DISTINCT_DERIVATION_WORDS);
}

#[test]
#[should_panic(expected = "derivation must not contain a placeholder word")]
fn validate_derivation_rejects_placeholder_derivation() {
    validate_derivation("todo todo todo todo", Path::new("synthetic.json"));
}
