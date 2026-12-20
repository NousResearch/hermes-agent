#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden WAL quarantine, recovery, and quick-check contracts.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::HermesError;
use hermes_storage::StateStore;
use rusqlite::Connection;
use serde::Deserialize;
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "a0e9591e6389a553c9f9d8c483babbefe271c882";
const BACKUP_TIMESTAMP_RADIUS_SECONDS: i64 = 60;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    version: u32,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    id: String,
    operation: Operation,
    #[serde(default)]
    wal_data: Option<String>,
    #[serde(default)]
    shm_data: Option<String>,
    #[serde(default)]
    target_data: Option<String>,
    #[serde(default)]
    backup_data: Option<String>,
    #[serde(default)]
    records: Option<usize>,
    expected: Value,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    QuarantineMissingWal,
    QuarantineRegularWal,
    QuarantineSymlinkWal,
    QuarantineExistingBackup,
    QuickCheckHealthy,
    QuickCheckCorruptPage,
    OpenHealthy,
    OpenCorruptWithoutWal,
    OpenCorruptWithWal,
}

fn database_path(case: &ContractCase, directory: &Path) -> PathBuf {
    let id = &case.id;
    directory.join(format!("{id}.db"))
}

fn sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(suffix);
    PathBuf::from(value)
}

fn backup_prefix(db_path: &Path) -> String {
    let file_name = db_path.file_name().unwrap().to_string_lossy();
    format!("{file_name}-wal.corrupt.")
}

fn backup_paths(db_path: &Path) -> Vec<PathBuf> {
    let prefix = backup_prefix(db_path);
    let mut paths: Vec<PathBuf> = fs::read_dir(db_path.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|name| name.starts_with(&prefix))
        })
        .collect();
    paths.sort();
    paths
}

fn is_backup_path(db_path: &Path, path: &Path) -> bool {
    if path.parent() != db_path.parent() {
        return false;
    }
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    name.strip_prefix(&backup_prefix(db_path))
        .is_some_and(|timestamp| timestamp.parse::<i64>().is_ok())
}

fn path_present(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Ok(_) => true,
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => panic!("failed to inspect path: {error}"),
    }
}

fn read_text(path: &Path) -> String {
    String::from_utf8(fs::read(path).unwrap()).unwrap()
}

fn quick_check_status(store: &StateStore) -> &'static str {
    match store.quick_check() {
        Ok(true) => "healthy",
        Ok(false) => "false",
        Err(_) => "error",
    }
}

fn sqlite_wal_checksum(
    bytes: &[u8],
    mut checksum_one: u32,
    mut checksum_two: u32,
    big_endian: bool,
) -> (u32, u32) {
    for chunk in bytes.as_chunks::<8>().0 {
        let word = |offset: usize| {
            [
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]
        };
        let (value_one, value_two) = if big_endian {
            (u32::from_be_bytes(word(0)), u32::from_be_bytes(word(4)))
        } else {
            (u32::from_le_bytes(word(0)), u32::from_le_bytes(word(4)))
        };
        checksum_one = checksum_one
            .wrapping_add(value_one)
            .wrapping_add(checksum_two);
        checksum_two = checksum_two
            .wrapping_add(value_two)
            .wrapping_add(checksum_one);
    }
    (checksum_one, checksum_two)
}

fn corrupt_wal_page_size(wal: &mut [u8], corrupt_page_size: u16) {
    assert!(wal.len() >= 32, "WAL header is present");
    let magic = u32::from_be_bytes([wal[0], wal[1], wal[2], wal[3]]);
    let big_endian = match magic {
        0x377f_0682 => false,
        0x377f_0683 => true,
        other => panic!("unexpected WAL magic: {other:#010x}"),
    };
    let page_size = usize::try_from(u32::from_be_bytes([wal[8], wal[9], wal[10], wal[11]]))
        .expect("WAL page size fits usize");
    assert!(page_size >= 512, "WAL page size is valid");
    assert!(
        wal.len() >= 32 + 24 + page_size,
        "WAL contains at least one frame"
    );

    let (mut checksum_one, mut checksum_two) = sqlite_wal_checksum(&wal[..24], 0, 0, big_endian);
    wal[24..28].copy_from_slice(&checksum_one.to_be_bytes());
    wal[28..32].copy_from_slice(&checksum_two.to_be_bytes());

    let mut offset = 32;
    let mut mutated_page_one = false;
    while offset + 24 + page_size <= wal.len() {
        let page_number = u32::from_be_bytes([
            wal[offset],
            wal[offset + 1],
            wal[offset + 2],
            wal[offset + 3],
        ]);
        if page_number == 1 {
            let page_size_field = offset + 24 + 16;
            wal[page_size_field..page_size_field + 2]
                .copy_from_slice(&corrupt_page_size.to_be_bytes());
            mutated_page_one = true;
        }
        let (next_one, next_two) = sqlite_wal_checksum(
            &wal[offset..offset + 8],
            checksum_one,
            checksum_two,
            big_endian,
        );
        let (next_one, next_two) = sqlite_wal_checksum(
            &wal[offset + 24..offset + 24 + page_size],
            next_one,
            next_two,
            big_endian,
        );
        checksum_one = next_one;
        checksum_two = next_two;
        wal[offset + 16..offset + 20].copy_from_slice(&checksum_one.to_be_bytes());
        wal[offset + 20..offset + 24].copy_from_slice(&checksum_two.to_be_bytes());
        offset += 24 + page_size;
    }
    assert!(mutated_page_one, "WAL contains a page-1 frame");
}

fn evaluate_quarantine_missing_wal(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    fs::write(&db_path, b"d").unwrap();

    let result = match StateStore::quarantine_wal_sidecar(&db_path) {
        Ok(None) => "none",
        Ok(Some(_)) => "some",
        Err(_) => "error",
    };
    json!({
        "backup_count": backup_paths(&db_path).len(),
        "db_intact": fs::read(&db_path).unwrap() == b"d",
        "result": result,
    })
}

fn evaluate_quarantine_regular_wal(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    let wal_path = sidecar_path(&db_path, "-wal");
    let shm_path = sidecar_path(&db_path, "-shm");
    fs::write(&db_path, b"d").unwrap();
    fs::write(&wal_path, case.wal_data.as_deref().unwrap()).unwrap();
    fs::write(&shm_path, case.shm_data.as_deref().unwrap()).unwrap();

    let (result, backup) = match StateStore::quarantine_wal_sidecar(&db_path) {
        Ok(Some(backup)) => ("some", Some(backup)),
        Ok(None) => ("none", None),
        Err(_) => ("error", None),
    };
    json!({
        "backup_bytes": backup.as_ref().map(|path| read_text(path)),
        "backup_count": backup_paths(&db_path).len(),
        "backup_is_regular": backup.as_ref().is_some_and(|path| fs::symlink_metadata(path).unwrap().is_file()),
        "backup_path_valid": backup.as_ref().is_some_and(|path| is_backup_path(&db_path, path)),
        "db_intact": fs::read(&db_path).unwrap() == b"d",
        "result": result,
        "shm_present": path_present(&shm_path),
        "wal_present": path_present(&wal_path),
    })
}

#[cfg(unix)]
fn evaluate_quarantine_symlink_wal(case: &ContractCase) -> Value {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    let wal_path = sidecar_path(&db_path, "-wal");
    let target_path = directory.path().join("t");
    fs::write(&db_path, b"d").unwrap();
    fs::write(&target_path, case.target_data.as_deref().unwrap()).unwrap();
    symlink(&target_path, &wal_path).unwrap();

    let (result, message) = match StateStore::quarantine_wal_sidecar(&db_path) {
        Ok(_) => ("ok", None),
        Err(error) => ("error", Some(error.to_string())),
    };
    let refused = message
        .as_deref()
        .is_some_and(|message| message.contains("refusing symlink WAL sidecar"));
    json!({
        "backup_count": backup_paths(&db_path).len(),
        "db_intact": fs::read(&db_path).unwrap() == b"d",
        "refused": refused,
        "result": result,
        "target_bytes": read_text(&target_path),
        "target_present": path_present(&target_path),
        "wal_is_symlink": fs::symlink_metadata(&wal_path).unwrap().file_type().is_symlink(),
    })
}

#[cfg(not(unix))]
fn evaluate_quarantine_symlink_wal(_case: &ContractCase) -> Value {
    unreachable!("the symlink WAL case is skipped on this platform")
}

fn evaluate_quarantine_existing_backup(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    let wal_path = sidecar_path(&db_path, "-wal");
    let shm_path = sidecar_path(&db_path, "-shm");
    let wal_data = case.wal_data.as_deref().unwrap();
    let backup_data = case.backup_data.as_deref().unwrap();
    fs::write(&db_path, b"d").unwrap();
    fs::write(&wal_path, wal_data).unwrap();
    fs::write(&shm_path, case.shm_data.as_deref().unwrap()).unwrap();

    let now = i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs(),
    )
    .unwrap();
    let mut destinations = Vec::new();
    // The public helper owns the clock; use a wide window around the collision.
    for timestamp in
        (now - BACKUP_TIMESTAMP_RADIUS_SECONDS)..=(now + BACKUP_TIMESTAMP_RADIUS_SECONDS)
    {
        let destination = sidecar_path(&wal_path, &format!(".corrupt.{timestamp}"));
        fs::write(&destination, backup_data).unwrap();
        destinations.push(destination);
    }

    let (result, message) = match StateStore::quarantine_wal_sidecar(&db_path) {
        Ok(_) => ("ok", None),
        Err(error) => ("error", Some(error.to_string())),
    };
    let conflict = message
        .as_deref()
        .is_some_and(|message| message.contains("WAL quarantine destination already exists"));
    json!({
        "backup_count": backup_paths(&db_path).len(),
        "backups_intact": destinations.iter().all(|path| fs::read(path).unwrap() == backup_data.as_bytes()),
        "conflict": conflict,
        "db_intact": fs::read(&db_path).unwrap() == b"d",
        "result": result,
        "shm_bytes": read_text(&shm_path),
        "shm_present": path_present(&shm_path),
        "wal_bytes": read_text(&wal_path),
        "wal_present": path_present(&wal_path),
    })
}

fn evaluate_quick_check_healthy(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    let (result, check) = match StateStore::open(&db_path) {
        Ok(store) => ("ok", quick_check_status(&store)),
        Err(_) => ("error", "not_run"),
    };
    json!({
        "check": check,
        "result": result,
    })
}

fn evaluate_quick_check_corrupt_page(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    let store = StateStore::open(&db_path).unwrap();
    let payload_sha256 = "0123456789abcdef".repeat(4);
    for index in 0..case.records.unwrap() {
        let result_key = format!("k{index:04}");
        let inserted = store
            .record_detached_result_once(&result_key, None, &payload_sha256, 1_000)
            .unwrap();
        assert!(inserted);
    }
    drop(store);

    let mut bytes = fs::read(&db_path).unwrap();
    assert_eq!(&bytes[..16], b"SQLite format 3\0");
    let encoded_page_size = u16::from_be_bytes([bytes[16], bytes[17]]);
    let page_size = if encoded_page_size == 1 {
        65_536
    } else {
        usize::from(encoded_page_size)
    };
    assert!(bytes.len() > page_size * 2);
    assert_eq!(bytes.len() % page_size, 0);
    let last_page = bytes.len() - page_size;
    bytes[last_page..].fill(0xa5);
    fs::write(&db_path, bytes).unwrap();
    let corrupted = fs::read(&db_path).unwrap()[last_page..]
        .iter()
        .all(|byte| *byte == 0xa5);

    let Ok(store) = StateStore::open(&db_path) else {
        return json!({
            "check": "not_run",
            "corrupted": corrupted,
            "result": "open_error",
        });
    };
    let check = match store.quick_check() {
        Err(HermesError::Storage(message))
            if message.contains("database disk image is malformed") =>
        {
            "storage_corruption"
        }
        Err(HermesError::Storage(_)) => "storage_error",
        Err(_) => "other_error",
        Ok(true) => "healthy",
        Ok(false) => "false",
    };
    json!({
        "check": check,
        "corrupted": corrupted,
        "result": "ok",
    })
}

fn evaluate_open_healthy(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    drop(StateStore::open(&db_path).unwrap());

    let (result, backup, check) = match StateStore::open_with_wal_quarantine(&db_path) {
        Ok((store, backup)) => {
            let backup = if backup.is_some() { "some" } else { "none" };
            ("ok", backup, quick_check_status(&store))
        }
        Err(_) => ("error", "not_run", "not_run"),
    };
    json!({
        "backup": backup,
        "check": check,
        "result": result,
    })
}

fn evaluate_open_corrupt_without_wal(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    let corrupt_bytes = vec![b'x'; 100];
    fs::write(&db_path, &corrupt_bytes).unwrap();

    let (result, missing_wal_error) = match StateStore::open_with_wal_quarantine(&db_path) {
        Ok(_) => ("ok", false),
        Err(error) => (
            "error",
            error
                .to_string()
                .contains("SQLite corruption recovery requires a WAL sidecar"),
        ),
    };
    json!({
        "backup_count": backup_paths(&db_path).len(),
        "db_intact": fs::read(&db_path).unwrap() == corrupt_bytes,
        "missing_wal_error": missing_wal_error,
        "result": result,
    })
}

fn evaluate_open_corrupt_with_wal(case: &ContractCase) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let db_path = database_path(case, directory.path());
    let donor_path = directory.path().join("d.db");
    let wal_path = sidecar_path(&db_path, "-wal");
    let shm_path = sidecar_path(&db_path, "-shm");

    drop(StateStore::open(&db_path).unwrap());
    assert!(!path_present(&wal_path));
    let database = fs::read(&db_path).unwrap();
    let database_page_size = u16::from_be_bytes([database[16], database[17]]);
    let corrupt_page_size = if database_page_size == 8192 {
        4096_u16
    } else {
        8192_u16
    };
    fs::copy(&db_path, &donor_path).unwrap();

    let donor = Connection::open(&donor_path).unwrap();
    donor
        .execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA wal_autocheckpoint = 0;
             PRAGMA wal_checkpoint(TRUNCATE);
             BEGIN;
             CREATE TABLE probe (payload BLOB);
             INSERT INTO probe VALUES (zeroblob(8192));
             COMMIT;",
        )
        .unwrap();
    let donor_wal_path = sidecar_path(&donor_path, "-wal");
    let mut corrupt_wal = fs::read(&donor_wal_path).unwrap();
    drop(donor);

    corrupt_wal_page_size(&mut corrupt_wal, corrupt_page_size);
    fs::write(&wal_path, &corrupt_wal).unwrap();
    match fs::remove_file(&shm_path) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => panic!("failed to remove stale SHM sidecar: {error}"),
    }

    let (result, store, backup) = match StateStore::open_with_wal_quarantine(&db_path) {
        Ok((store, backup)) => ("ok", Some(store), backup),
        Err(_) => ("error", None, None),
    };
    let check = store.as_ref().map_or("not_run", quick_check_status);
    drop(store);
    let backups = backup_paths(&db_path);
    json!({
        "backup": backup.as_ref().map_or("none", |_| "some"),
        "backup_count": backups.len(),
        "backup_is_regular": backup.as_ref().is_some_and(|path| fs::symlink_metadata(path).unwrap().is_file()),
        "backup_matches_wal": backup.as_ref().is_some_and(|path| fs::read(path).unwrap() == corrupt_wal),
        "backup_path_valid": backup.as_ref().is_some_and(|path| is_backup_path(&db_path, path)),
        "check": check,
        "db_intact": fs::read(&db_path).unwrap() == database,
        "result": result,
        "shm_present": path_present(&shm_path),
        "wal_present": path_present(&wal_path),
    })
}

fn evaluate(case: &ContractCase) -> Value {
    match case.operation {
        Operation::QuarantineMissingWal => evaluate_quarantine_missing_wal(case),
        Operation::QuarantineRegularWal => evaluate_quarantine_regular_wal(case),
        Operation::QuarantineSymlinkWal => evaluate_quarantine_symlink_wal(case),
        Operation::QuarantineExistingBackup => evaluate_quarantine_existing_backup(case),
        Operation::QuickCheckHealthy => evaluate_quick_check_healthy(case),
        Operation::QuickCheckCorruptPage => evaluate_quick_check_corrupt_page(case),
        Operation::OpenHealthy => evaluate_open_healthy(case),
        Operation::OpenCorruptWithoutWal => evaluate_open_corrupt_without_wal(case),
        Operation::OpenCorruptWithWal => evaluate_open_corrupt_with_wal(case),
    }
}

#[test]
fn storage_wal_quarantine_contract_matches_every_golden_case_twice() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/storage_wal_quarantine_contract.json");
    let bytes = fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.version, 1);
    assert_eq!(fixture.family, "storage_wal_quarantine_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 9);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        #[cfg(not(unix))]
        if matches!(case.operation, Operation::QuarantineSymlinkWal) {
            continue;
        }

        let name = case.name.as_str();
        let first = serde_json::to_vec(&evaluate(case)).unwrap();
        let second = serde_json::to_vec(&evaluate(case)).unwrap();
        let expected = serde_json::to_vec(&case.expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
}
