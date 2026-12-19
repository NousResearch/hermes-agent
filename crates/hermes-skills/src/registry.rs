//! Multi-root skill registry: discovery, precedence resolution, search, and
//! the full create/patch/remove/install lifecycle for user skills.
//!
//! Discovery walks every configured root with `walkdir`, confines each read
//! with a `PathPolicy` rooted at the containing skill root, and de-duplicates
//! by skill name with `UserHome` winning over `Project` > `Bundled` >
//! `Optional`. All mutating operations are strictly confined to the user's
//! `<HERMES_HOME>/skills` tree and refuse symlinked or traversing paths.

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::fs::File;
use std::io::Read;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
#[cfg(unix)]
use std::time::UNIX_EPOCH;
use std::time::{Duration, SystemTime};

use hermes_core::{HermesError, HermesHome, HermesResult, ensure_private_dir};
use hermes_security::PathPolicy;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use walkdir::WalkDir;

use crate::error::SkillError;
use crate::frontmatter::{self, ParsedSkill, SkillFrontmatter};

/// Canonical filename of a skill document inside its skill directory.
const SKILL_FILE: &str = "SKILL.md";

/// Category directory used when a skill has no explicit category.
const DEFAULT_CATEGORY_DIR: &str = "custom";

/// Prefix for sibling staging directories created during atomic skill installs.
const STAGING_DIR_PREFIX: &str = ".install-staging-";

/// Monotonic counter ensuring unique staging directory names within a process.
static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Description budget (chars) per entry in the compact catalog index.
const INDEX_DESC_MAX_CHARS: usize = 110;

/// Discovery and installation traversal limits.
pub(crate) const MAX_SKILL_DISCOVERY_DEPTH: usize = 8;
pub(crate) const MAX_DISCOVERED_SKILLS: usize = 1_024;
pub(crate) const MAX_INSTALL_DEPTH: usize = 8;
pub(crate) const MAX_INSTALL_FILES: usize = 128;
pub(crate) const MAX_INSTALL_FILE_BYTES: u64 = 256 * 1024;
pub(crate) const MAX_INSTALL_TOTAL_BYTES: u64 = 2 * 1024 * 1024;

/// Maximum number of path-scoped stat, digest, and parsed-record entries retained by one registry.
const FILE_CACHE_MAX_ENTRIES: usize = 2_048;

/// Oversized raw files or decoded records are never retained in the cache.
const FILE_CACHE_MAX_DOCUMENT_BYTES: u64 = frontmatter::MAX_SKILL_FILE_BYTES as u64;

/// Fresh timestamps can remain unchanged across a same-tick write, so they cannot back a cache hit yet.
const RACY_STAT_WINDOW: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileSignature {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    modified_ns: i128,
    #[cfg(unix)]
    ctime_ns: i128,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    device: u64,
}

impl FileSignature {
    fn from_metadata(metadata: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;

            let nanos = |seconds, subsecond| {
                i128::from(seconds) * i128::from(1_000_000_000_u32) + i128::from(subsecond)
            };
            Self {
                len: metadata.len(),
                modified: metadata.modified().ok(),
                modified_ns: nanos(metadata.mtime(), metadata.mtime_nsec()),
                ctime_ns: nanos(metadata.ctime(), metadata.ctime_nsec()),
                inode: metadata.ino(),
                device: metadata.dev(),
            }
        }
        #[cfg(not(unix))]
        Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
        }
    }

    #[cfg(unix)]
    fn is_racy(self, window: Duration) -> bool {
        if window.is_zero() {
            return false;
        }
        let Ok(elapsed) = SystemTime::now().duration_since(UNIX_EPOCH) else {
            return true;
        };
        let now_ns = i128::try_from(elapsed.as_nanos()).unwrap_or(i128::MAX);
        let window_ns = i128::try_from(window.as_nanos()).unwrap_or(i128::MAX);
        now_ns.saturating_sub(self.modified_ns.max(self.ctime_ns)) < window_ns
    }

    #[cfg(not(unix))]
    fn is_racy(self, _window: Duration) -> bool {
        false
    }

    fn updated_at(self) -> OffsetDateTime {
        self.modified
            .map_or_else(OffsetDateTime::now_utc, OffsetDateTime::from)
    }
}

#[derive(Debug)]
struct FileCacheEntry {
    signature: FileSignature,
    record: SkillRecord,
    access_tick: u64,
}

type FileCacheKey = (SkillSource, PathBuf);

#[derive(Debug)]
struct SkillFileCache {
    entries: HashMap<FileCacheKey, FileCacheEntry>,
    lru: BTreeMap<u64, FileCacheKey>,
    access_tick: u64,
    max_entries: usize,
    racy_window: Duration,
    reuse_enabled: bool,
    generation: u64,
    hits: u64,
    misses: u64,
}

impl SkillFileCache {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            access_tick: 0,
            max_entries,
            racy_window: RACY_STAT_WINDOW,
            reuse_enabled: cfg!(unix),
            generation: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn lookup(
        &mut self,
        source: SkillSource,
        path: &Path,
        signature: FileSignature,
    ) -> Option<SkillRecord> {
        let key = (source, path.to_path_buf());
        let cached = if self.reuse_enabled && !signature.is_racy(self.racy_window) {
            self.entries
                .get(&key)
                .filter(|entry| entry.signature == signature)
                .map(|entry| entry.record.clone())
        } else {
            None
        };
        if let Some(record) = cached {
            self.hits = self.hits.saturating_add(1);
            self.touch(&key);
            Some(record)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    fn publish(
        &mut self,
        source: SkillSource,
        path: &Path,
        signature: FileSignature,
        record: SkillRecord,
        generation: u64,
    ) {
        if !self.reuse_enabled
            || self.generation != generation
            || self.max_entries == 0
            || signature.len > FILE_CACHE_MAX_DOCUMENT_BYTES
            || record_approximate_bytes(&record) > frontmatter::MAX_SKILL_FILE_BYTES
        {
            return;
        }
        let key = (source, path.to_path_buf());
        if !self.entries.contains_key(&key) {
            while self.entries.len() >= self.max_entries {
                let Some((_, oldest)) = self.lru.pop_first() else {
                    break;
                };
                self.entries.remove(&oldest);
            }
        }
        let access_tick = self.entries.get(&key).map_or(0, |entry| entry.access_tick);
        self.entries.insert(
            key.clone(),
            FileCacheEntry {
                signature,
                record,
                access_tick,
            },
        );
        self.touch(&key);
    }

    fn touch(&mut self, key: &FileCacheKey) {
        let Some(old_tick) = self.entries.get(key).map(|entry| entry.access_tick) else {
            return;
        };
        self.lru.remove(&old_tick);
        if self.access_tick == u64::MAX {
            self.rebase_access_ticks();
        }
        self.access_tick = self.access_tick.saturating_add(1);
        let access_tick = self.access_tick;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.access_tick = access_tick;
            self.lru.insert(access_tick, key.clone());
        }
    }

    fn rebase_access_ticks(&mut self) {
        let ordered = std::mem::take(&mut self.lru);
        self.access_tick = 0;
        for (_, key) in ordered {
            self.access_tick = self.access_tick.saturating_add(1);
            let access_tick = self.access_tick;
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.access_tick = access_tick;
                self.lru.insert(access_tick, key);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.access_tick = 0;
    }
}

/// Where a discovered skill came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillSource {
    /// The user's profile home (`<HERMES_HOME>/skills`); wins all conflicts.
    UserHome,
    /// Skills shipped with the Hermes distribution.
    Bundled,
    /// Optional add-on roots (e.g. plugin-provided skill packs).
    Optional,
    /// Project-local skill directories; overrides bundled skills.
    Project,
}

impl SkillSource {
    /// De-duplication precedence: `UserHome` > `Project` > `Bundled` > `Optional`.
    #[must_use]
    pub fn precedence(self) -> u8 {
        match self {
            Self::UserHome => 3,
            Self::Project => 2,
            Self::Bundled => 1,
            Self::Optional => 0,
        }
    }
}

/// A discovered skill together with its resolved provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillRecord {
    /// Unique skill name (validated slug).
    pub name: String,
    /// Human-readable description from the frontmatter.
    pub description: String,
    /// Optional category from the frontmatter.
    pub category: Option<String>,
    /// Free-form tags from the frontmatter.
    pub tags: Vec<String>,
    /// Invocation trigger phrases from the frontmatter.
    pub triggers: Vec<String>,
    /// Root this skill was discovered in.
    pub source: SkillSource,
    /// Path of the backing `SKILL.md`.
    pub path: PathBuf,
    /// SHA-256 hex digest of the raw `SKILL.md` bytes.
    pub content_sha256: String,
    /// Last modification timestamp of the backing file (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
}

impl SkillRecord {
    /// Serialize this record to a pretty JSON document for inspection or export.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if serialization fails.
    pub fn to_json(&self) -> HermesResult<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Multi-root skill registry and lifecycle manager.
///
/// The registry treats the user home skills directory as the only writable
/// root; every other root is read-only discovery input.
#[derive(Debug, Clone)]
pub struct SkillManager {
    /// Discovery roots in resolution order (user home first).
    roots: Vec<(SkillSource, PathBuf)>,
    /// The user's writable skills directory.
    home_skills_dir: PathBuf,
    /// Stat-keyed parsed records shared by registry clones.
    file_cache: Arc<Mutex<SkillFileCache>>,
    /// Serializes create, install, and remove across registry clones.
    write_lock: Arc<Mutex<()>>,
}

impl SkillManager {
    /// Construct a registry over the user home plus additional read-only roots.
    #[must_use]
    pub fn new(home: &HermesHome, extra_roots: Vec<(SkillSource, PathBuf)>) -> Self {
        let home_skills_dir = home.skills_dir();
        let mut roots = Vec::with_capacity(extra_roots.len().saturating_add(1));
        roots.push((SkillSource::UserHome, home_skills_dir.clone()));
        roots.extend(extra_roots);
        Self {
            roots,
            home_skills_dir,
            file_cache: Arc::new(Mutex::new(SkillFileCache::new(FILE_CACHE_MAX_ENTRIES))),
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Clear cached skill records across clones and advance the generation so
    /// reads started before this reload cannot publish stale entries afterward.
    pub fn reload(&self) {
        let mut cache = self.cache_lock();
        cache.clear();
        cache.generation = cache.generation.wrapping_add(1);
    }

    fn cache_lock(&self) -> MutexGuard<'_, SkillFileCache> {
        match self.file_cache.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                let mut cache = poisoned.into_inner();
                cache.clear();
                self.file_cache.clear_poison();
                cache
            }
        }
    }

    fn write_lock(&self) -> MutexGuard<'_, ()> {
        self.write_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn cached_record_from_file(
        &self,
        source: SkillSource,
        path: &Path,
        file: &File,
    ) -> HermesResult<SkillRecord> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(HermesError::Security(format!(
                "refusing to read non-regular skill file: {}",
                path.display()
            )));
        }
        self.cached_record_with_verifier(
            source,
            path,
            &metadata,
            || {
                read_bounded_utf8_file_with_metadata(
                    file,
                    &metadata,
                    path,
                    FILE_CACHE_MAX_DOCUMENT_BYTES,
                )
            },
            || {
                file.metadata()
                    .ok()
                    .map(|current| FileSignature::from_metadata(&current))
            },
        )
    }

    #[cfg(test)]
    fn cached_record_with_reader<F>(
        &self,
        source: SkillSource,
        path: &Path,
        metadata: &std::fs::Metadata,
        read: F,
    ) -> HermesResult<SkillRecord>
    where
        F: FnOnce() -> HermesResult<String>,
    {
        self.cached_record_with_verifier(source, path, metadata, read, || {
            File::open(path)
                .and_then(|file| file.metadata())
                .ok()
                .map(|current| FileSignature::from_metadata(&current))
        })
    }

    fn cached_record_with_verifier<F, V>(
        &self,
        source: SkillSource,
        path: &Path,
        metadata: &std::fs::Metadata,
        read: F,
        post_signature: V,
    ) -> HermesResult<SkillRecord>
    where
        F: FnOnce() -> HermesResult<String>,
        V: FnOnce() -> Option<FileSignature>,
    {
        let signature = FileSignature::from_metadata(metadata);
        let (cached, generation, racy_window) = {
            let mut cache = self.cache_lock();
            let cached = cache.lookup(source, path, signature);
            (cached, cache.generation, cache.racy_window)
        };
        if let Some(record) = cached {
            return Ok(record);
        }

        let raw = read()?;
        let parsed = frontmatter::parse_frontmatter_metadata(&raw)?;
        let record = record_from_parsed_at(source, path.to_path_buf(), &parsed, signature);
        let unchanged_after_read = post_signature().is_some_and(|current| current == signature);
        if signature.len <= FILE_CACHE_MAX_DOCUMENT_BYTES
            && !signature.is_racy(racy_window)
            && unchanged_after_read
        {
            self.cache_lock()
                .publish(source, path, signature, record.clone(), generation);
        }
        Ok(record)
    }

    #[cfg(test)]
    fn configure_file_cache(&self, max_entries: usize, racy_window: Duration) {
        let mut cache = self.cache_lock();
        cache.max_entries = max_entries;
        cache.racy_window = racy_window;
    }

    #[cfg(test)]
    fn file_cache_stats(&self) -> (usize, u64, u64) {
        let cache = self.cache_lock();
        (cache.entries.len(), cache.hits, cache.misses)
    }

    /// Discover all skills across the configured roots.
    ///
    /// Skills are de-duplicated by name with `UserHome` winning over
    /// `Project`, which in turn wins over `Bundled` and then `Optional`
    /// (ties broken by lexicographically smallest path so the result never
    /// depends on filesystem iteration order), and the result is sorted
    /// deterministically by name. Malformed `SKILL.md` documents are skipped
    /// with a warning instead of failing the whole scan.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if the scan cannot be completed.
    pub fn discover(&self) -> HermesResult<Vec<SkillRecord>> {
        let mut best: BTreeMap<String, SkillRecord> = BTreeMap::new();
        let mut discovered_count = 0_usize;
        for (source, root) in &self.roots {
            if discovered_count >= MAX_DISCOVERED_SKILLS {
                break;
            }
            let eff_root = effective_root(root);
            if !eff_root.is_dir() {
                tracing::debug!(root = %eff_root.display(), source = ?source, "skill root missing; skipping");
                continue;
            }
            tracing::trace!(root = %eff_root.display(), "scanning skill root");
            let policy = PathPolicy::new(&eff_root)?;
            let walk = WalkDir::new(&eff_root)
                .follow_links(false)
                .max_depth(MAX_SKILL_DISCOVERY_DEPTH + 1)
                .into_iter()
                .filter_entry(|entry| {
                    entry.depth() == 0
                        || !entry.file_type().is_dir()
                        || !entry
                            .file_name()
                            .as_encoded_bytes()
                            .starts_with(STAGING_DIR_PREFIX.as_bytes())
                });
            for entry in walk {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(err) => {
                        tracing::warn!(error = %err, "skipping unreadable entry during skill discovery");
                        continue;
                    }
                };
                if !entry.file_type().is_file() || entry.file_name() != OsStr::new(SKILL_FILE) {
                    continue;
                }
                if discovered_count >= MAX_DISCOVERED_SKILLS {
                    tracing::warn!(
                        limit = MAX_DISCOVERED_SKILLS,
                        "skill discovery limit reached"
                    );
                    break;
                }
                discovered_count = discovered_count.saturating_add(1);
                let path = entry.path();
                let file = match policy.open_read(path) {
                    Ok(file) => file,
                    Err(err) => {
                        tracing::warn!(path = %path.display(), error = %err, "refusing unconfined skill read");
                        continue;
                    }
                };
                let record = match self.cached_record_from_file(*source, path, &file) {
                    Ok(record) => record,
                    Err(err) => {
                        tracing::warn!(path = %path.display(), error = %err, "skipping unreadable or malformed skill document");
                        continue;
                    }
                };
                let replace = match best.get(&record.name) {
                    None => true,
                    Some(existing) => {
                        record.source.precedence() > existing.source.precedence()
                            || (record.source.precedence() == existing.source.precedence()
                                && record.path < existing.path)
                    }
                };
                if replace {
                    best.insert(record.name.clone(), record);
                }
            }
        }
        let count = best.len();
        tracing::debug!(count, "skill discovery complete");
        // BTreeMap iteration is ordered by key, so records come out sorted by name.
        Ok(best.into_values().collect())
    }

    /// Fetch a skill by exact name, returning its metadata and full body.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if the read is refused or fails.
    pub fn get(&self, name: &str) -> HermesResult<Option<(SkillRecord, String)>> {
        let Some(record) = self.discover()?.into_iter().find(|r| r.name == name) else {
            return Ok(None);
        };
        self.load_skill_from_record(name, &record).map(Some)
    }

    fn load_skill_from_record(
        &self,
        expected_name: &str,
        record: &SkillRecord,
    ) -> HermesResult<(SkillRecord, String)> {
        let (raw, signature) = self.read_raw_with_signature(record)?;
        let parsed = frontmatter::parse_skill_markdown(&raw)?;
        frontmatter::validate(&parsed.frontmatter)?;
        if parsed.frontmatter.name != expected_name {
            return Err(HermesError::Validation(format!(
                "skill file '{}' declared name '{}' instead of expected '{expected_name}'",
                record.path.display(),
                parsed.frontmatter.name
            )));
        }
        let fresh_record =
            record_from_parsed_at(record.source, record.path.clone(), &parsed, signature);
        Ok((fresh_record, parsed.body))
    }

    /// Case-insensitive relevance search over name, description, tags,
    /// triggers, and category.
    ///
    /// Results are ranked by relevance score (exact name > name prefix > name
    /// substring > tag > trigger > category > description) with ties broken by
    /// name so the ordering is deterministic. An empty query returns all
    /// skills in name order.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery fails.
    pub fn search(&self, query: &str) -> HermesResult<Vec<SkillRecord>> {
        let records = self.discover()?;
        let needle = query.trim().to_lowercase();
        if needle.is_empty() {
            return Ok(records);
        }
        let mut scored: Vec<(u32, SkillRecord)> = records
            .into_iter()
            .filter_map(|record| {
                let score = relevance(&record, &needle);
                (score > 0).then_some((score, record))
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        Ok(scored.into_iter().map(|(_, record)| record).collect())
    }

    /// Create a new user skill under `<home_skills_dir>/<category_or_custom>/<name>/`.
    ///
    /// Refuses to overwrite an existing user skill with the same name.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on validation failure, conflict, or refusal.
    pub fn create(&self, fm: &SkillFrontmatter, body: &str) -> HermesResult<SkillRecord> {
        let rendered = frontmatter::render_skill_markdown(fm, body)?;
        frontmatter::validate_ingested_document(&rendered)?;
        let parsed = frontmatter::parse_skill_markdown(&rendered)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        let category = category_dir_name(fm)?;
        let record_target = self
            .home_skills_dir
            .join(&category)
            .join(&fm.name)
            .join(SKILL_FILE);
        {
            let _write_guard = self.write_lock();
            ensure_private_dir(&self.home_skills_dir)?;
            let home_root = effective_root(&self.home_skills_dir);
            let target = home_root.join(&category).join(&fm.name).join(SKILL_FILE);
            if self.has_user_skill(&fm.name)? {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "skill '{}' already exists at {}",
                    fm.name,
                    record_target.display()
                ))));
            }
            let policy = PathPolicy::new(&home_root)?;
            #[cfg(unix)]
            let _parent_fd = policy.ensure_dir_and_open_parent(&target, true)?;
            ensure_target_absent(&target, &fm.name)?;
            policy
                .write_new_atomic(&target, rendered.as_bytes(), true)
                .map_err(|err| match err {
                    HermesError::Io(io_err)
                        if io_err.kind() == std::io::ErrorKind::AlreadyExists =>
                    {
                        HermesError::from(SkillError::Conflict(format!(
                            "skill '{}' already exists at {}",
                            fm.name,
                            record_target.display()
                        )))
                    }
                    err => err,
                })?;
        }
        tracing::info!(skill = %fm.name, "created user skill");
        Ok(record_from_parsed(
            SkillSource::UserHome,
            record_target,
            &parsed,
        ))
    }

    /// Patch a user skill by replacing exactly one occurrence of `old_text`.
    ///
    /// The patch is applied atomically (temp file + rename) and refuses when
    /// `old_text` is missing, ambiguous (more than one occurrence), or when
    /// the skill is not a writable user skill.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on validation failure, not-found, or refusal.
    pub fn patch(&self, name: &str, old_text: &str, new_text: &str) -> HermesResult<SkillRecord> {
        let record = self.require_user_skill(name)?;
        if old_text.is_empty() {
            return Err(HermesError::from(SkillError::Validation(
                "patch old_text must not be empty".to_owned(),
            )));
        }
        let policy = PathPolicy::new(effective_root(&self.home_skills_dir))?;
        let mut patched_record = None;
        policy.update_file_atomic_bounded(
            &record.path,
            FILE_CACHE_MAX_DOCUMENT_BYTES,
            |_, bytes| {
                let raw = std::str::from_utf8(bytes).map_err(|_| {
                    SkillError::Validation(format!("{SKILL_FILE} is not valid UTF-8"))
                })?;
                let occurrences = raw.matches(old_text).count();
                if occurrences == 0 {
                    return Err(SkillError::NotFound(format!(
                        "patch target text not found in skill '{name}'"
                    ))
                    .into());
                }
                if occurrences > 1 {
                    return Err(SkillError::Conflict(format!(
                        "patch target text is ambiguous: {occurrences} occurrences in skill '{name}'"
                    ))
                    .into());
                }
                let patched_len = raw
                    .len()
                    .checked_sub(old_text.len())
                    .and_then(|base| base.checked_add(new_text.len()));
                if patched_len.is_none_or(|len| len > frontmatter::MAX_SKILL_FILE_BYTES) {
                    return Err(SkillError::Validation(format!(
                        "skill document exceeds the {}-byte limit",
                        frontmatter::MAX_SKILL_FILE_BYTES
                    ))
                    .into());
                }
                let patched = raw.replacen(old_text, new_text, 1);
                frontmatter::validate_ingested_document(&patched)?;
                let parsed = frontmatter::parse_skill_markdown(&patched)?;
                frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
                if parsed.frontmatter.name != record.name {
                    return Err(SkillError::Validation(format!(
                        "patch must not rename skill '{}' to '{}'",
                        record.name, parsed.frontmatter.name
                    ))
                    .into());
                }
                let new_category = category_dir_name(&parsed.frontmatter)?;
                let old_category = record.category.as_deref().unwrap_or(DEFAULT_CATEGORY_DIR);
                if new_category != old_category {
                    return Err(SkillError::Validation(format!(
                        "patch must not change category of skill '{}' from '{old_category}' to '{new_category}'",
                        record.name
                    ))
                    .into());
                }
                patched_record = Some(record_from_parsed(
                    SkillSource::UserHome,
                    record.path.clone(),
                    &parsed,
                ));
                Ok(patched.into_bytes())
            },
        )?;
        let patched_record = patched_record.ok_or_else(|| {
            HermesError::Validation("skill patch completed without a parsed record".to_owned())
        })?;
        tracing::info!(skill = %name, "patched user skill");
        Ok(patched_record)
    }

    /// Remove a user skill directory within the user skills root.
    ///
    /// Returns `true` when a skill was removed, `false` when no skill with
    /// that name exists. Read-only sources (bundled/project/optional) are
    /// refused.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on refusal or filesystem failure.
    pub fn remove(&self, name: &str) -> HermesResult<bool> {
        let _write_guard = self.write_lock();
        let Some(record) = self.discover()?.into_iter().find(|r| r.name == name) else {
            return Ok(false);
        };
        if record.source != SkillSource::UserHome {
            return Err(HermesError::from(SkillError::Validation(format!(
                "skill '{name}' is read-only (source: {:?}); only user skills can be removed",
                record.source
            ))));
        }
        self.remove_skill_dir(&record)?;
        tracing::info!(skill = %name, "removed user skill");
        Ok(true)
    }

    /// Install a skill from a source directory into the user skills root.
    ///
    /// The source must contain a valid `SKILL.md`; all regular files are
    /// copied preserving relative layout. Symlinks and other non-regular
    /// entries anywhere in the source tree are rejected, and an existing user
    /// skill with the same name is never overwritten.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] on validation failure, conflict, or refusal.
    pub fn install_from_dir(&self, source_dir: &Path) -> HermesResult<SkillRecord> {
        let src_root = validated_source_root(source_dir)?;
        let read_policy = PathPolicy::new(&src_root)?;
        let skill_source = src_root.join(SKILL_FILE);
        let skill_file = match read_policy.open_read(&skill_source) {
            Ok(file) => file,
            Err(HermesError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(SkillError::NotFound(format!(
                    "skill source has no {SKILL_FILE}: {}",
                    source_dir.display()
                ))
                .into());
            }
            Err(err) => return Err(err),
        };
        let skill_md =
            read_bounded_file(&skill_file, &skill_source, FILE_CACHE_MAX_DOCUMENT_BYTES)?;
        let raw = std::str::from_utf8(&skill_md)
            .map_err(|_| SkillError::Validation(format!("{SKILL_FILE} is not valid UTF-8")))?;
        frontmatter::validate_ingested_document(raw)?;
        let parsed = frontmatter::parse_skill_markdown(raw)?;
        frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
        let category = category_dir_name(&parsed.frontmatter)?;
        let target_skill_md = self
            .home_skills_dir
            .join(&category)
            .join(&parsed.frontmatter.name)
            .join(SKILL_FILE);
        let mut total_bytes = skill_md.len() as u64;
        let mut files = vec![(PathBuf::from(SKILL_FILE), skill_md)];
        for entry in WalkDir::new(&src_root).follow_links(false) {
            let entry =
                entry.map_err(|err| SkillError::Io(std::io::Error::other(err.to_string())))?;
            if entry.depth() > MAX_INSTALL_DEPTH {
                return Err(SkillError::Validation(format!(
                    "skill source exceeds the maximum depth of {MAX_INSTALL_DEPTH}: {}",
                    entry.path().display()
                ))
                .into());
            }
            let file_type = entry.file_type();
            if file_type.is_dir() {
                continue;
            }
            if file_type.is_symlink() {
                return Err(HermesError::from(SkillError::Security(format!(
                    "rejecting symlink in skill source: {}",
                    entry.path().display()
                ))));
            }
            if !file_type.is_file() {
                return Err(HermesError::from(SkillError::Security(format!(
                    "rejecting non-regular file in skill source: {}",
                    entry.path().display()
                ))));
            }
            let path = entry.path();
            if path == skill_source.as_path() {
                continue;
            }
            if files.len() >= MAX_INSTALL_FILES {
                return Err(SkillError::Validation(format!(
                    "skill source exceeds the {MAX_INSTALL_FILES}-file limit"
                ))
                .into());
            }
            let relative = path
                .strip_prefix(&src_root)
                .map_err(|_| {
                    SkillError::Security(format!("path escapes source root: {}", path.display()))
                })?
                .to_path_buf();
            if relative
                .components()
                .any(|c| matches!(c, Component::ParentDir))
            {
                return Err(HermesError::from(SkillError::Security(format!(
                    "rejecting traversal in skill source: {}",
                    path.display()
                ))));
            }
            let file = read_policy.open_read(path)?;
            let remaining = MAX_INSTALL_TOTAL_BYTES.saturating_sub(total_bytes);
            let bytes = read_bounded_file(&file, path, MAX_INSTALL_FILE_BYTES.min(remaining))?;
            total_bytes = total_bytes.saturating_add(bytes.len() as u64);
            if total_bytes > MAX_INSTALL_TOTAL_BYTES {
                return Err(SkillError::Validation(format!(
                    "skill source exceeds the {MAX_INSTALL_TOTAL_BYTES}-byte total limit"
                ))
                .into());
            }
            files.push((relative, bytes));
        }
        self.install_staged_files(&category, &parsed.frontmatter.name, &files)?;
        tracing::info!(skill = %parsed.frontmatter.name, "installed user skill from directory");
        Ok(record_from_parsed(
            SkillSource::UserHome,
            target_skill_md,
            &parsed,
        ))
    }

    fn install_staged_files(
        &self,
        category: &str,
        skill_name: &str,
        files: &[(PathBuf, Vec<u8>)],
    ) -> HermesResult<()> {
        let _write_guard = self.write_lock();
        self.install_staged_files_locked(category, skill_name, files)
    }

    fn install_staged_files_locked(
        &self,
        category: &str,
        skill_name: &str,
        files: &[(PathBuf, Vec<u8>)],
    ) -> HermesResult<()> {
        ensure_private_dir(&self.home_skills_dir)?;
        let home_root = effective_root(&self.home_skills_dir);
        let policy = PathPolicy::new(&home_root)?;
        let category_dir = home_root.join(category);
        let target_root = category_dir.join(skill_name);
        if self.has_user_skill(skill_name)? {
            return Err(HermesError::from(SkillError::Conflict(format!(
                "skill '{skill_name}' already exists at {}",
                target_root.join(SKILL_FILE).display()
            ))));
        }
        #[cfg(unix)]
        let (category_fd, _) = policy.ensure_dir_and_open_parent(&target_root, true)?;
        #[cfg(not(unix))]
        {
            let checked = policy.check_write(&target_root)?;
            if let Some(parent) = checked.parent() {
                std::fs::create_dir_all(parent)?;
            }
            policy.check_write(&target_root)?;
        }
        ensure_target_absent(&target_root, skill_name)?;
        #[cfg(unix)]
        let mut guard = create_staging_dir(&home_root, &category_dir, &policy, &category_fd)?;
        #[cfg(not(unix))]
        let mut guard = create_staging_dir(&home_root, &category_dir, &policy)?;
        for (relative, bytes) in files {
            let destination = guard.staging_dir.join(relative);
            policy.write_atomic(&destination, bytes, true)?;
        }
        #[cfg(not(unix))]
        policy.check_write(&target_root)?;
        #[cfg(unix)]
        let publish_result =
            PathPolicy::rename_noreplace_at(&category_fd, &guard.staging_name, skill_name);
        #[cfg(not(unix))]
        let publish_result = std::fs::rename(&guard.staging_dir, &target_root);
        if let Err(err) = publish_result {
            return match err.kind() {
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty => {
                    Err(HermesError::from(SkillError::Conflict(format!(
                        "skill '{skill_name}' already exists at {}",
                        target_root.display()
                    ))))
                }
                _ => Err(err.into()),
            };
        }
        guard.commit();
        Ok(())
    }

    /// Render a compact, deterministic catalog index for the system prompt.
    ///
    /// The index lists at most `max_items` skills (sorted by name) with their
    /// tags and a one-line description. It deliberately excludes volatile data
    /// (paths, digests, timestamps) so repeated renders are byte-identical and
    /// prompt caches stay valid.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery fails.
    pub fn render_catalog_index(&self, max_items: usize) -> HermesResult<String> {
        let records = self.discover()?;
        let total = records.len();
        let mut index = format!("## Skills ({total})\n");
        for record in records.iter().take(max_items) {
            index.push_str(&catalog_entry(record));
        }
        if total > max_items {
            let more = format!("... and {} more\n", total - max_items);
            index.push_str(&more);
        }
        Ok(index)
    }

    /// Export the full discovered catalog as a deterministic JSON document.
    ///
    /// # Errors
    ///
    /// Returns a [`HermesError`] if discovery or serialization fails.
    pub fn export_catalog_json(&self) -> HermesResult<String> {
        let records = self.discover()?;
        Ok(serde_json::to_string_pretty(&records)?)
    }

    /// Read the raw document of an already-discovered record together with its
    /// `fstat`-derived signature from the same confined descriptor.
    fn read_raw_with_signature(
        &self,
        record: &SkillRecord,
    ) -> HermesResult<(String, FileSignature)> {
        let Some(root) = self.root_containing(&record.path) else {
            return Err(HermesError::Security(format!(
                "skill path outside all configured roots: {}",
                record.path.display()
            )));
        };
        let policy = PathPolicy::new(&root)?;
        let file = policy.open_read(&record.path)?;
        let metadata = file.metadata()?;
        let signature = FileSignature::from_metadata(&metadata);
        let raw = read_bounded_utf8_file_with_metadata(
            &file,
            &metadata,
            &record.path,
            FILE_CACHE_MAX_DOCUMENT_BYTES,
        )?;
        Ok((raw, signature))
    }

    #[cfg(test)]
    fn read_raw(&self, record: &SkillRecord) -> HermesResult<String> {
        self.read_raw_with_signature(record).map(|(raw, _)| raw)
    }

    /// The (canonicalized when possible) root containing `path`, if any.
    fn root_containing(&self, path: &Path) -> Option<PathBuf> {
        self.roots
            .iter()
            .map(|(_, root)| effective_root(root))
            .find(|root| path.strip_prefix(root).is_ok())
    }

    /// Whether a writable user skill with this name already exists.
    fn has_user_skill(&self, name: &str) -> HermesResult<bool> {
        Ok(self
            .discover()?
            .into_iter()
            .any(|r| r.name == name && r.source == SkillSource::UserHome))
    }

    /// Resolve a skill name to an existing, writable user skill record.
    fn require_user_skill(&self, name: &str) -> HermesResult<SkillRecord> {
        let Some(record) = self.discover()?.into_iter().find(|r| r.name == name) else {
            return Err(HermesError::from(SkillError::NotFound(format!(
                "skill '{name}' not found"
            ))));
        };
        if record.source != SkillSource::UserHome {
            return Err(HermesError::from(SkillError::Validation(format!(
                "skill '{name}' is read-only (source: {:?}); only user skills can be modified",
                record.source
            ))));
        }
        Ok(record)
    }

    /// Remove a user skill's directory after full confinement checks.
    fn remove_skill_dir(&self, record: &SkillRecord) -> HermesResult<()> {
        let Some(skill_dir) = record.path.parent() else {
            return Err(HermesError::Security(format!(
                "skill '{}' has no parent directory",
                record.name
            )));
        };
        let home_root = effective_root(&self.home_skills_dir);
        let Ok(relative) = skill_dir.strip_prefix(&home_root) else {
            return Err(HermesError::Security(format!(
                "refusing to remove directory outside the user skills root: {}",
                skill_dir.display()
            )));
        };
        if relative.as_os_str().is_empty() {
            return Err(HermesError::Security(
                "refusing to remove the user skills root itself".to_owned(),
            ));
        }
        let mut components = relative.components();
        let (Some(Component::Normal(category)), Some(Component::Normal(skill_name)), None) =
            (components.next(), components.next(), components.next())
        else {
            return Err(HermesError::Security(format!(
                "refusing to remove directory outside '<category>/<name>' layout: {}",
                skill_dir.display()
            )));
        };
        if category.as_encoded_bytes().starts_with(b".")
            || skill_name.as_encoded_bytes().starts_with(b".")
        {
            return Err(HermesError::Validation(
                "refusing to remove staging or hidden skill directory".to_owned(),
            ));
        }
        let policy = PathPolicy::new(&home_root)?;
        #[cfg(unix)]
        let _ = policy.open_dir(skill_dir)?;
        #[cfg(not(unix))]
        let _ = policy.check_read(skill_dir)?;
        for entry in WalkDir::new(skill_dir).follow_links(false).min_depth(2) {
            let entry = entry.map_err(std::io::Error::from)?;
            if entry.file_name() == OsStr::new(SKILL_FILE) {
                return Err(HermesError::Security(format!(
                    "refusing to remove skill directory containing nested {SKILL_FILE}: {}",
                    entry.path().display()
                )));
            }
        }
        policy.remove_dir_recursive(skill_dir)
    }
}

/// Build a [`SkillRecord`] from a parsed document and its provenance.
fn record_from_parsed(source: SkillSource, path: PathBuf, parsed: &ParsedSkill) -> SkillRecord {
    let updated_at = updated_at_of(&path);
    record_from_parsed_with_timestamp(source, path, parsed, updated_at)
}

fn record_from_parsed_at(
    source: SkillSource,
    path: PathBuf,
    parsed: &ParsedSkill,
    signature: FileSignature,
) -> SkillRecord {
    record_from_parsed_with_timestamp(source, path, parsed, signature.updated_at())
}

fn record_from_parsed_with_timestamp(
    source: SkillSource,
    path: PathBuf,
    parsed: &ParsedSkill,
    updated_at: OffsetDateTime,
) -> SkillRecord {
    SkillRecord {
        name: parsed.frontmatter.name.clone(),
        description: parsed.frontmatter.description.clone(),
        category: parsed.frontmatter.category.clone(),
        tags: parsed.frontmatter.tags.clone(),
        triggers: parsed.frontmatter.triggers.clone(),
        source,
        content_sha256: parsed.content_sha256.clone(),
        updated_at,
        path,
    }
}

/// Relevance score of `record` for a lowercased `needle` (0 means no match).
fn relevance(record: &SkillRecord, needle: &str) -> u32 {
    let name = record.name.to_lowercase();
    let mut score = 0_u32;
    if name == needle {
        score += 100;
    } else if name.starts_with(needle) {
        score += 60;
    } else if name.contains(needle) {
        score += 40;
    }
    let tags: Vec<String> = record.tags.iter().map(|t| t.to_lowercase()).collect();
    if tags.iter().any(|t| t == needle) {
        score += 30;
    } else if tags.iter().any(|t| t.contains(needle)) {
        score += 15;
    }
    if record
        .triggers
        .iter()
        .any(|t| t.to_lowercase().contains(needle))
    {
        score += 20;
    }
    if let Some(category) = &record.category
        && category.to_lowercase().contains(needle)
    {
        score += 10;
    }
    if record.description.to_lowercase().contains(needle) {
        score += 5;
    }
    score
}

/// Canonicalize `root` when possible so path comparisons and confinement
/// checks agree regardless of how the root was specified.
fn effective_root(root: &Path) -> PathBuf {
    root.canonicalize().unwrap_or_else(|_| root.to_path_buf())
}

/// File modification time as a UTC timestamp, falling back to now.
fn updated_at_of(path: &Path) -> OffsetDateTime {
    match std::fs::metadata(path).and_then(|meta| meta.modified()) {
        Ok(modified) => OffsetDateTime::from(modified),
        Err(_) => OffsetDateTime::now_utc(),
    }
}

/// Category directory name for a skill (`custom` when unset), validated as a slug.
fn category_dir_name(fm: &SkillFrontmatter) -> Result<String, SkillError> {
    match &fm.category {
        Some(category) => {
            frontmatter::validate_slug(category)?;
            Ok(category.clone())
        }
        None => Ok(DEFAULT_CATEGORY_DIR.to_owned()),
    }
}

struct StagingDirGuard {
    home_root: PathBuf,
    staging_dir: PathBuf,
    #[cfg(unix)]
    staging_name: String,
    #[cfg(unix)]
    _staging_fd: OwnedFd,
    committed: bool,
}

impl StagingDirGuard {
    const fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Ok(policy) = PathPolicy::new(&self.home_root)
            && let Err(err) = policy.remove_dir_recursive(&self.staging_dir)
        {
            tracing::warn!(
                path = %self.staging_dir.display(),
                error = %err,
                "failed to clean up skill install staging directory"
            );
        }
    }
}

fn ensure_target_absent(target: &Path, skill_name: &str) -> HermesResult<()> {
    match std::fs::symlink_metadata(target) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Ok(_) => Err(HermesError::from(SkillError::Conflict(format!(
            "skill '{skill_name}' already exists at {}",
            target.display()
        )))),
        Err(err) => Err(err.into()),
    }
}

fn create_staging_dir(
    home_root: &Path,
    category_dir: &Path,
    policy: &PathPolicy,
    #[cfg(unix)] category_fd: &OwnedFd,
) -> HermesResult<StagingDirGuard> {
    #[cfg(not(unix))]
    {
        let meta = std::fs::symlink_metadata(category_dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(HermesError::Security(format!(
                "skill category path is not a real directory: {}",
                category_dir.display()
            )));
        }
    }
    let pid = std::process::id();
    for _ in 0..1_024 {
        let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let staging_name = format!("{STAGING_DIR_PREFIX}{seq}-{pid}");
        let candidate = category_dir.join(&staging_name);
        #[cfg(unix)]
        let result = PathPolicy::mkdir_private_at(category_fd, &staging_name);
        #[cfg(not(unix))]
        let result = {
            policy.check_write(&candidate)?;
            std::fs::DirBuilder::new()
                .recursive(false)
                .create(&candidate)
        };
        match result {
            Ok(()) => {
                #[cfg(unix)]
                let staging_fd = match policy.open_dir(&candidate) {
                    Ok((fd, _)) => fd,
                    Err(err) => {
                        let _ = policy.remove_dir_recursive(&candidate);
                        return Err(err);
                    }
                };
                return Ok(StagingDirGuard {
                    home_root: home_root.to_path_buf(),
                    staging_dir: candidate,
                    #[cfg(unix)]
                    staging_name,
                    #[cfg(unix)]
                    _staging_fd: staging_fd,
                    committed: false,
                });
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
    Err(HermesError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique skill install staging directory",
    )))
}

fn read_bounded_file(file: &File, path: &Path, max_bytes: u64) -> HermesResult<Vec<u8>> {
    let metadata = file.metadata()?;
    read_bounded_file_with_metadata(file, &metadata, path, max_bytes)
}

fn read_bounded_file_with_metadata(
    file: &File,
    metadata: &std::fs::Metadata,
    path: &Path,
    max_bytes: u64,
) -> HermesResult<Vec<u8>> {
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing to read non-regular skill file: {}",
            path.display()
        )));
    }
    if metadata.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "skill file '{}' exceeds the {max_bytes}-byte limit",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(HermesError::Validation(format!(
            "skill file '{}' grew past the {max_bytes}-byte limit",
            path.display()
        )));
    }
    Ok(bytes)
}

fn read_bounded_utf8_file_with_metadata(
    file: &File,
    metadata: &std::fs::Metadata,
    path: &Path,
    max_bytes: u64,
) -> HermesResult<String> {
    let bytes = read_bounded_file_with_metadata(file, metadata, path, max_bytes)?;
    String::from_utf8(bytes).map_err(|_| {
        HermesError::Validation(format!(
            "skill file '{}' is not valid UTF-8",
            path.display()
        ))
    })
}

fn record_approximate_bytes(record: &SkillRecord) -> usize {
    std::mem::size_of::<SkillRecord>()
        .saturating_add(record.name.len())
        .saturating_add(record.description.len())
        .saturating_add(record.category.as_deref().map_or(0, str::len))
        .saturating_add(record.tags.iter().map(String::len).sum::<usize>())
        .saturating_add(record.triggers.iter().map(String::len).sum::<usize>())
        .saturating_add(record.path.as_os_str().len())
        .saturating_add(record.content_sha256.len())
}

/// Validate an install source directory, returning its effective root.
fn validated_source_root(source_dir: &Path) -> Result<PathBuf, SkillError> {
    let meta = std::fs::symlink_metadata(source_dir)?;
    if meta.file_type().is_symlink() {
        return Err(SkillError::Security(format!(
            "refusing symlinked skill source directory: {}",
            source_dir.display()
        )));
    }
    if !meta.is_dir() {
        return Err(SkillError::Validation(format!(
            "skill source is not a directory: {}",
            source_dir.display()
        )));
    }
    Ok(effective_root(source_dir))
}

/// Return `true` for every ASCII and Unicode line boundary recognized by Python
/// `str.splitlines()` (matching upstream `NousResearch/hermes-agent@19330eea492`).
const fn is_line_break(ch: char) -> bool {
    matches!(
        ch,
        '\n' | '\r'
            | '\x0b'
            | '\x0c'
            | '\x1c'
            | '\x1d'
            | '\x1e'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

fn catalog_entry(record: &SkillRecord) -> String {
    let tags = compact_catalog_tags(&record.tags);
    let tags = if tags.is_empty() {
        String::new()
    } else {
        format!(" [{tags}]")
    };
    let name = compact_catalog_field(&record.name, 64);
    let name = if name.is_empty() {
        "unnamed".to_owned()
    } else {
        name
    };
    format!(
        "- {name}{tags}: {}\n",
        compact_description(&record.description)
    )
}

fn compact_catalog_tags(tags: &[String]) -> String {
    let mut compact = Vec::new();
    let mut total_bytes = 0_usize;
    for raw in tags.iter().take(frontmatter::MAX_TAGS) {
        let tag = compact_catalog_field(raw, frontmatter::MAX_TAG_BYTES);
        if tag.is_empty()
            || total_bytes.saturating_add(tag.len()) > frontmatter::MAX_TOTAL_TAG_BYTES
        {
            continue;
        }
        total_bytes = total_bytes.saturating_add(tag.len());
        compact.push(tag);
    }
    compact.join(", ")
}

fn compact_catalog_field(raw: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut pending_ws = String::new();
    let mut chars = raw.chars().peekable();
    while let Some(raw) = chars.next() {
        let Some(ch) = normalized_catalog_char(raw, &mut chars) else {
            continue;
        };
        if matches!(ch, '[' | ']') {
            continue;
        }
        if ch.is_whitespace() {
            if !out.is_empty() && out.len().saturating_add(pending_ws.len()) < max_bytes {
                pending_ws.push(ch);
            }
            continue;
        }
        if !pending_ws.is_empty() {
            if out.len().saturating_add(pending_ws.len()) >= max_bytes {
                break;
            }
            out.push_str(&pending_ws);
            pending_ws.clear();
        }
        if out.len().saturating_add(ch.len_utf8()) > max_bytes {
            break;
        }
        out.push(ch);
    }
    out
}

fn normalized_catalog_char(
    raw: char,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> Option<char> {
    if raw == '\r' {
        let _ = chars.next_if_eq(&'\n');
        Some(' ')
    } else if is_line_break(raw) {
        Some(' ')
    } else if raw.is_control() || frontmatter::is_dangerous_invisible(raw) {
        None
    } else {
        Some(raw)
    }
}

/// One-line, length-capped description for the compact catalog index.
///
/// Every line break becomes a space, while other control characters, bidi
/// formatting controls, and zero-width characters are removed. Outer
/// whitespace is trimmed and output is capped at [`INDEX_DESC_MAX_CHARS`]
/// Unicode scalar values plus `"..."` when longer.
fn compact_description(description: &str) -> String {
    let mut out = String::with_capacity(INDEX_DESC_MAX_CHARS + 3);
    let mut out_chars = 0_usize;
    let mut pending_ws = String::new();
    let mut pending_ws_chars = 0_usize;
    let mut pending_ws_overflowed = false;
    let mut chars = description.chars().peekable();
    while let Some(raw) = chars.next() {
        let Some(ch) = normalized_catalog_char(raw, &mut chars) else {
            continue;
        };
        if ch.is_whitespace() {
            if out_chars == 0 {
                continue;
            }
            let remaining = INDEX_DESC_MAX_CHARS.saturating_sub(out_chars);
            if pending_ws_chars < remaining {
                pending_ws.push(ch);
                pending_ws_chars += 1;
            } else {
                pending_ws_overflowed = true;
            }
        } else {
            if !pending_ws.is_empty() {
                out.push_str(&pending_ws);
                out_chars += pending_ws_chars;
                pending_ws.clear();
                pending_ws_chars = 0;
            }
            if pending_ws_overflowed || out_chars >= INDEX_DESC_MAX_CHARS {
                out.push_str("...");
                return out;
            }
            out.push(ch);
            out_chars += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::cell::Cell;

    use super::*;
    use tempfile::tempdir;

    fn manager_with_one_skill(description: &str) -> (tempfile::TempDir, SkillManager, PathBuf) {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = SkillManager::new(&home, Vec::new());
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES, Duration::ZERO);
        let skill_dir = home.skills_dir().join("custom/memo");
        std::fs::create_dir_all(&skill_dir)
            .unwrap_or_else(|error| panic!("skill directory: {error}"));
        let path = skill_dir.join(SKILL_FILE);
        write_skill(&path, "memo", description);
        (directory, manager, path)
    }

    fn write_skill(path: &Path, name: &str, description: &str) {
        let raw =
            format!("---\nname: {name}\ndescription: {description}\ntags: [original]\n---\nbody\n");
        std::fs::write(path, raw).unwrap_or_else(|error| panic!("skill write: {error}"));
    }

    fn empty_manager() -> (tempfile::TempDir, SkillManager, PathBuf) {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        (
            directory,
            SkillManager::new(&home, Vec::new()),
            home.skills_dir(),
        )
    }

    fn assert_skill_conflict(error: &HermesError) {
        assert!(
            matches!(
                &error,
                HermesError::Validation(message) if message.starts_with("skill conflict:")
            ),
            "expected skill conflict, got {error:?}"
        );
    }

    #[cfg(unix)]
    fn load_record(
        manager: &SkillManager,
        path: &Path,
        reads: &Cell<usize>,
    ) -> HermesResult<SkillRecord> {
        let metadata = std::fs::metadata(path).unwrap_or_else(|error| panic!("metadata: {error}"));
        manager.cached_record_with_reader(SkillSource::UserHome, path, &metadata, || {
            reads.set(reads.get().saturating_add(1));
            Ok(std::fs::read_to_string(path)?)
        })
    }

    #[cfg(unix)]
    #[test]
    fn unchanged_file_reuses_cached_digest_and_reload_clears_across_clones() {
        let (_directory, manager, path) = manager_with_one_skill("first");
        let reads = Cell::new(0);
        let first = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        let second = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(first, second);
        assert_eq!(reads.get(), 1);
        assert_eq!(manager.file_cache_stats(), (1, 1, 1));

        manager.clone().reload();
        assert_eq!(manager.file_cache_stats().0, 0);
        let reloaded = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reloaded.content_sha256, first.content_sha256);
        assert_eq!(reads.get(), 2);
        assert_eq!(manager.file_cache_stats(), (1, 1, 2));
    }

    #[cfg(unix)]
    #[test]
    fn in_flight_read_started_before_reload_cannot_publish_after_reload() {
        let (_directory, manager, path) = manager_with_one_skill("stale");
        let metadata =
            std::fs::symlink_metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let reloader = manager.clone();
        let record = manager
            .cached_record_with_reader(SkillSource::UserHome, &path, &metadata, || {
                reloader.reload();
                Ok(std::fs::read_to_string(&path)?)
            })
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(record.description, "stale");
        assert_eq!(manager.file_cache_stats().0, 0);
    }

    #[cfg(unix)]
    #[test]
    fn overlapping_roots_preserve_distinct_skill_source_provenance_and_precedence() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let shared_root = directory.path().join("shared-skills");
        let skill_dir = shared_root.join("overlap");
        std::fs::create_dir_all(&skill_dir)
            .unwrap_or_else(|error| panic!("skill directory: {error}"));
        write_skill(&skill_dir.join(SKILL_FILE), "overlap", "shared root");

        let manager = SkillManager::new(
            &home,
            vec![
                (SkillSource::Optional, shared_root.clone()),
                (SkillSource::Project, shared_root),
            ],
        );
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES, Duration::ZERO);
        let discovered = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        let skill = discovered
            .iter()
            .find(|record| record.name == "overlap")
            .unwrap_or_else(|| panic!("expected overlap skill"));
        assert_eq!(skill.source, SkillSource::Project);
        assert_eq!(manager.file_cache_stats().0, 2);
    }

    #[cfg(unix)]
    #[test]
    fn same_length_timestamp_restoring_edit_invalidates_cached_record() {
        let (_directory, manager, path) = manager_with_one_skill("first");
        let reads = Cell::new(0);
        let first = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        let modified = std::fs::metadata(&path)
            .and_then(|metadata| metadata.modified())
            .unwrap_or_else(|error| panic!("modified: {error}"));

        let replacement = path.with_file_name("SKILL.md.replacement");
        write_skill(&replacement, "memo", "other");
        let replacement_file = std::fs::OpenOptions::new()
            .write(true)
            .open(&replacement)
            .unwrap_or_else(|error| panic!("open replacement: {error}"));
        replacement_file
            .set_modified(modified)
            .unwrap_or_else(|error| panic!("restore mtime: {error}"));
        drop(replacement_file);
        std::fs::rename(&replacement, &path).unwrap_or_else(|error| panic!("rename: {error}"));

        let changed = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(changed.description, "other");
        assert_ne!(changed.content_sha256, first.content_sha256);
        assert_eq!(reads.get(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn failed_read_never_poisons_cache_and_is_retried() {
        let (_directory, manager, path) = manager_with_one_skill("valid");
        let reads = Cell::<usize>::new(0);
        let metadata = std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let failed =
            manager.cached_record_with_reader(SkillSource::UserHome, &path, &metadata, || {
                reads.set(reads.get().saturating_add(1));
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "injected read failure",
                )
                .into())
            });
        assert!(failed.is_err());
        assert_eq!(manager.file_cache_stats().0, 0);

        let recovered = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(recovered.description, "valid");
        assert_eq!(recovered.content_sha256.len(), 64);
        assert_eq!(reads.get(), 2);
        let cached = load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(cached, recovered);
        assert_eq!(reads.get(), 2);
        assert_eq!(manager.file_cache_stats(), (1, 1, 2));
    }

    #[cfg(unix)]
    #[test]
    fn parsed_record_cache_stays_bounded_at_configured_cap() {
        const CAP: usize = 4;

        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = SkillManager::new(&home, Vec::new());
        manager.configure_file_cache(CAP, Duration::ZERO);
        for index in 0..CAP + 3 {
            let skill_dir = home.skills_dir().join(format!("custom/skill-{index}"));
            std::fs::create_dir_all(&skill_dir)
                .unwrap_or_else(|error| panic!("skill directory: {error}"));
            write_skill(
                &skill_dir.join(SKILL_FILE),
                &format!("skill-{index}"),
                "bounded",
            );
        }

        let records = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(records.len(), CAP + 3);
        assert_eq!(manager.file_cache_stats().0, CAP);
        assert_eq!(manager.cache_lock().lru.len(), CAP);
        manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(manager.file_cache_stats().0, CAP);
        assert_eq!(manager.cache_lock().lru.len(), CAP);
    }

    #[cfg(unix)]
    #[test]
    fn file_cache_evicts_least_recently_used_entry_after_touch() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let path = directory.path().join(SKILL_FILE);
        write_skill(&path, "cached", "record");
        let metadata = std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let signature = FileSignature::from_metadata(&metadata);
        let record = SkillRecord {
            name: "cached".to_owned(),
            description: "record".to_owned(),
            category: None,
            tags: Vec::new(),
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: PathBuf::from("unused"),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::now_utc(),
        };
        let first = (SkillSource::UserHome, PathBuf::from("first"));
        let second = (SkillSource::UserHome, PathBuf::from("second"));
        let third = (SkillSource::UserHome, PathBuf::from("third"));
        let mut cache = SkillFileCache::new(2);
        let generation = cache.generation;
        for key in [&first, &second] {
            cache.publish(key.0, &key.1, signature, record.clone(), generation);
        }

        cache.touch(&first);
        cache.publish(third.0, &third.1, signature, record, generation);

        assert!(cache.entries.contains_key(&first));
        assert!(!cache.entries.contains_key(&second));
        assert!(cache.entries.contains_key(&third));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.lru.len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn racy_file_is_reread_until_its_signature_settles() {
        let (_directory, manager, path) = manager_with_one_skill("settling");
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES, RACY_STAT_WINDOW);
        let reads = Cell::new(0);
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reads.get(), 2);
        assert_eq!(manager.file_cache_stats().0, 0);

        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES, Duration::ZERO);
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reads.get(), 3);
        assert_eq!(manager.file_cache_stats(), (1, 1, 3));

        // Re-entering a racy window (e.g. backward clock step) must bypass cached hits.
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES, RACY_STAT_WINDOW);
        load_record(&manager, &path, &reads).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reads.get(), 4);
    }

    #[test]
    fn cached_record_is_an_isolated_owned_clone_for_each_caller() {
        let (_directory, manager, _path) = manager_with_one_skill("shared");
        let mut first = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        first[0].tags.push("caller-mutation".to_owned());
        first[0].description.push_str(" mutated");
        let second = manager.discover().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(second[0].tags, vec!["original"]);
        assert_eq!(second[0].description, "shared");
    }

    #[test]
    fn compact_description_neutralizes_all_line_breaks_and_preserves_inline_whitespace() {
        let breaks = [
            '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{0085}', '\u{2028}', '\u{2029}',
        ];
        for br in breaks {
            let input = format!("first{br}- injected: bullet");
            let rendered = compact_description(&input);
            assert_eq!(rendered, "first - injected: bullet", "break {br:?}");
            assert!(
                !rendered.chars().any(is_line_break),
                "line break {br:?} leaked into {rendered:?}"
            );
        }

        // CRLF collapses to a single space; reversed LF+CR and CR+CR count as two breaks.
        assert_eq!(compact_description("first\r\nsecond"), "first second");
        assert_eq!(compact_description("first\n\rsecond"), "first  second");
        assert_eq!(compact_description("first\r\rsecond"), "first  second");

        // Leading/trailing breaks (including FS/GS/RS) are trimmed cleanly.
        assert_eq!(
            compact_description("\x1c\u{2028}  hello\r\nworld  \u{2029}\x1e"),
            "hello world"
        );
        assert_eq!(
            compact_description("\n\r\x0b\x0c\x1c\x1d\x1e\u{0085}\u{2028}\u{2029}"),
            ""
        );

        // Non-line-break controls and invisible formatting are stripped; NBSP is preserved.
        assert_eq!(
            compact_description("col1\tcol2\u{00a0}unit"),
            "col1col2\u{00a0}unit"
        );
        assert_eq!(
            compact_description("safe\0\u{202e}\u{200b}text\u{2066}\u{feff}"),
            "safetext"
        );

        // Truncation operates on normalized Unicode scalar values at INDEX_DESC_MAX_CHARS.
        let exact = "é".repeat(INDEX_DESC_MAX_CHARS);
        assert_eq!(compact_description(&format!("  {exact}\r\n")), exact);
        let over = "é".repeat(INDEX_DESC_MAX_CHARS + 5);
        assert_eq!(compact_description(&over), format!("{exact}..."));
    }

    #[test]
    fn compact_description_strips_dangerous_control_and_invisible_scalars() {
        assert_eq!(
            compact_description("safe\x00\x1b\u{202e}\u{200b}\u{e0001} text"),
            "safe text"
        );
    }

    #[test]
    fn catalog_entry_sanitizes_and_bounds_untrusted_tags() {
        let record = SkillRecord {
            name: "demo\n# System".to_owned(),
            description: "safe\0\u{200b}description".to_owned(),
            category: None,
            tags: vec![
                "good], # System\n\u{202e}".to_owned(),
                "bad[".to_owned(),
                "x".repeat(60),
                "\0".to_owned(),
            ],
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: PathBuf::from("unused"),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::now_utc(),
        };
        let rendered = catalog_entry(&record);
        assert_eq!(rendered.lines().count(), 1);
        assert!(!rendered.contains("\n# System"));
        assert!(!rendered.contains('\0'));
        assert!(!rendered.contains('\u{202e}'));
        assert!(rendered.contains(&"x".repeat(48)));
        assert!(!rendered.contains(&"x".repeat(49)));
        assert!(rendered.contains("safedescription"));

        let too_many = (0..20)
            .map(|index| format!("tag{index}"))
            .collect::<Vec<_>>();
        let compact = compact_catalog_tags(&too_many);
        assert!(!compact.contains("tag16"));
        assert_eq!(compact.split(", ").count(), 16);

        let oversized_total = (0..16).map(|_| "é".repeat(24)).collect::<Vec<_>>();
        assert_eq!(
            compact_catalog_tags(&oversized_total).split(", ").count(),
            5
        );
    }

    #[cfg(unix)]
    #[test]
    fn read_raw_and_discovery_refuse_symlinks_and_fifos() {
        use std::os::unix::fs::symlink;
        use std::process::Command;

        let (_directory, manager, path) = manager_with_one_skill("safe");
        let record = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"))
            .remove(0);
        let outside = tempdir().unwrap_or_else(|error| panic!("outside: {error}"));
        let outside_skill = outside.path().join(SKILL_FILE);
        write_skill(&outside_skill, "escaped", "outside");
        std::fs::remove_file(&path).unwrap_or_else(|error| panic!("remove original: {error}"));
        symlink(&outside_skill, &path).unwrap_or_else(|error| panic!("skill symlink: {error}"));
        assert!(manager.read_raw(&record).is_err());

        let fifo_dir = path.parent().map_or_default(Path::to_path_buf).join("fifo");
        std::fs::create_dir_all(&fifo_dir)
            .unwrap_or_else(|error| panic!("fifo directory: {error}"));
        let fifo = fifo_dir.join(SKILL_FILE);
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap_or_else(|error| panic!("mkfifo: {error}"))
                .success()
        );
        let discovered = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover hostile entries: {error}"));
        assert_eq!(discovered.len(), 0);

        std::fs::remove_file(&path).unwrap_or_else(|error| panic!("remove symlink: {error}"));
        assert!(
            Command::new("mkfifo")
                .arg(&path)
                .status()
                .unwrap_or_else(|error| panic!("mkfifo original: {error}"))
                .success()
        );
        assert!(manager.read_raw(&record).is_err());
    }

    fn staging_entries(dir: &Path) -> Vec<String> {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        read_dir
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                name.starts_with(STAGING_DIR_PREFIX).then_some(name)
            })
            .collect()
    }

    #[test]
    fn patch_rejects_name_rename_and_category_corruption_without_modifying_disk() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = SkillManager::new(&home, Vec::new());
        let fm = SkillFrontmatter {
            name: "foo".to_owned(),
            description: "Original description".to_owned(),
            ..Default::default()
        };
        let created = manager
            .create(&fm, "body\n")
            .unwrap_or_else(|error| panic!("create: {error}"));
        let original =
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}"));

        let rename_err = manager.patch("foo", "name: foo", "name: bar").err();
        assert!(matches!(rename_err, Some(HermesError::Validation(_))));
        assert_eq!(
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );

        let traversal_err = manager
            .patch(
                "foo",
                "description: Original description",
                "description: Original description\ncategory: ../../evil",
            )
            .err();
        assert!(traversal_err.is_some());
        assert_eq!(
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );

        let desync_err = manager
            .patch(
                "foo",
                "description: Original description",
                "description: Original description\ncategory: ops",
            )
            .err();
        assert!(matches!(desync_err, Some(HermesError::Validation(_))));
        assert_eq!(
            std::fs::read_to_string(&created.path).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );
    }

    #[test]
    fn remove_refuses_category_dir_nested_skill_md_and_extra_depth() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = SkillManager::new(&home, Vec::new());
        let custom_dir = home.skills_dir().join("custom");
        let keep_dir = custom_dir.join("keep");
        let parent_dir = custom_dir.join("parent");
        let nested_dir = parent_dir.join("sub");
        for dir in [&keep_dir, &nested_dir] {
            std::fs::create_dir_all(dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        }
        write_skill(&custom_dir.join(SKILL_FILE), "cat-level", "category root");
        write_skill(&keep_dir.join(SKILL_FILE), "keep", "sibling skill");
        write_skill(&parent_dir.join(SKILL_FILE), "parent", "parent skill");
        write_skill(&nested_dir.join(SKILL_FILE), "sub", "nested skill");

        let cat_err = manager
            .remove("cat-level")
            .err()
            .unwrap_or_else(|| panic!("expected category-level remove to fail"));
        assert!(cat_err.to_string().contains("refusing"));
        assert!(custom_dir.join(SKILL_FILE).is_file());
        assert!(keep_dir.join(SKILL_FILE).is_file());

        let parent_err = manager
            .remove("parent")
            .err()
            .unwrap_or_else(|| panic!("expected parent-with-nested-skill remove to fail"));
        assert!(parent_err.to_string().contains("refusing"));
        assert!(parent_err.to_string().contains("nested"));
        assert!(nested_dir.join(SKILL_FILE).is_file());

        let deep_err = manager
            .remove("sub")
            .err()
            .unwrap_or_else(|| panic!("expected 3-segment remove to fail"));
        assert!(deep_err.to_string().contains("refusing"));
        assert!(nested_dir.join(SKILL_FILE).is_file());

        assert!(
            manager
                .remove("keep")
                .unwrap_or_else(|error| panic!("remove keep: {error}"))
        );
        assert!(!keep_dir.exists());
    }

    #[test]
    fn concurrent_create_succeeds_once_across_categories() {
        use std::sync::Barrier;

        const WORKERS: usize = 8;

        let (_directory, manager, skills_root) = empty_manager();
        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut handles = Vec::with_capacity(WORKERS);
        for index in 0..WORKERS {
            let manager = manager.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let fm = SkillFrontmatter {
                    name: "raced".to_owned(),
                    description: format!("writer {index}"),
                    category: Some(format!("category-{}", index % 3)),
                    ..Default::default()
                };
                barrier.wait();
                manager.create(&fm, "body\n")
            }));
        }
        let results = handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("create worker panicked"))
            })
            .collect::<Vec<_>>();
        let success_count = results.iter().filter(|result| result.is_ok()).count();
        assert_eq!(success_count, 1, "create results: {results:?}");
        for error in results.into_iter().filter_map(Result::err) {
            assert_skill_conflict(&error);
        }

        let skill_file_count = WalkDir::new(&skills_root)
            .follow_links(false)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry.file_type().is_file() && entry.file_name() == OsStr::new(SKILL_FILE)
            })
            .count();
        assert_eq!(
            skill_file_count, 1,
            "duplicate skill directories left behind"
        );
    }

    #[test]
    fn create_allows_existing_empty_dir_and_refuses_existing_skill_md() {
        let (_directory, manager, skills_root) = empty_manager();
        let target = skills_root.join("custom/empty-create");
        std::fs::create_dir_all(&target).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let fm = SkillFrontmatter {
            name: "empty-create".to_owned(),
            description: "created in existing directory".to_owned(),
            ..Default::default()
        };

        let created = manager
            .create(&fm, "body\n")
            .unwrap_or_else(|error| panic!("create in existing directory: {error}"));
        let skill_md = target.join(SKILL_FILE);
        assert_eq!(created.path, skill_md);
        let original = std::fs::read(&skill_md).unwrap_or_else(|error| panic!("read: {error}"));
        assert!(String::from_utf8_lossy(&original).contains("body"));

        let second_create = manager
            .create(&fm, "replacement body\n")
            .err()
            .unwrap_or_else(|| panic!("expected second create to conflict"));
        assert_skill_conflict(&second_create);
        assert_eq!(
            std::fs::read(&skill_md).unwrap_or_else(|error| panic!("read: {error}")),
            original
        );

        let occupied_dir = skills_root.join("custom/occupied-create");
        std::fs::create_dir_all(&occupied_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let occupied_md = occupied_dir.join(SKILL_FILE);
        std::fs::write(&occupied_md, b"do not overwrite")
            .unwrap_or_else(|error| panic!("write existing skill: {error}"));
        let occupied_fm = SkillFrontmatter {
            name: "occupied-create".to_owned(),
            description: "must not overwrite".to_owned(),
            ..Default::default()
        };
        let occupied_error = manager
            .create(&occupied_fm, "replacement body\n")
            .err()
            .unwrap_or_else(|| panic!("expected existing SKILL.md to conflict"));
        assert_skill_conflict(&occupied_error);
        assert_eq!(
            std::fs::read(&occupied_md).unwrap_or_else(|error| panic!("read: {error}")),
            b"do not overwrite"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let outside = tempdir().unwrap_or_else(|error| panic!("outside: {error}"));
            let victim = outside.path().join("victim");
            std::fs::write(&victim, b"outside unchanged")
                .unwrap_or_else(|error| panic!("write victim: {error}"));
            let linked_dir = skills_root.join("custom/linked-create");
            std::fs::create_dir_all(&linked_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
            let linked_md = linked_dir.join(SKILL_FILE);
            symlink(&victim, &linked_md).unwrap_or_else(|error| panic!("symlink: {error}"));
            let linked_fm = SkillFrontmatter {
                name: "linked-create".to_owned(),
                description: "must not follow".to_owned(),
                ..Default::default()
            };
            let linked_error = manager
                .create(&linked_fm, "replacement body\n")
                .err()
                .unwrap_or_else(|| panic!("expected symlinked SKILL.md to conflict"));
            assert_skill_conflict(&linked_error);
            assert_eq!(
                std::fs::read(&victim).unwrap_or_else(|error| panic!("read victim: {error}")),
                b"outside unchanged"
            );
            assert!(
                std::fs::symlink_metadata(&linked_md)
                    .unwrap_or_else(|error| panic!("stat linked skill: {error}"))
                    .file_type()
                    .is_symlink()
            );
        }
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );
    }

    #[test]
    fn staged_install_refuses_existing_empty_target_directory() {
        let (_directory, manager, skills_root) = empty_manager();
        let target = skills_root.join("custom/empty-install");
        std::fs::create_dir_all(&target).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let files = [(
            PathBuf::from(SKILL_FILE),
            b"---\nname: empty-install\ndescription: must not overwrite\n---\nbody\n".to_vec(),
        )];

        let error = manager
            .install_staged_files("custom", "empty-install", &files)
            .err()
            .unwrap_or_else(|| panic!("expected existing empty target to conflict"));

        assert_skill_conflict(&error);
        assert!(target.is_dir());
        assert!(!target.join(SKILL_FILE).exists());
        assert_eq!(
            staging_entries(&skills_root.join("custom")),
            Vec::<String>::new()
        );
    }

    #[cfg(unix)]
    #[test]
    fn create_and_staged_install_refuse_symlinked_category() {
        use std::os::unix::fs::symlink;

        let (_directory, manager, skills_root) = empty_manager();
        let outside = tempdir().unwrap_or_else(|error| panic!("outside: {error}"));
        std::fs::create_dir_all(&skills_root).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let category = skills_root.join("linked");
        symlink(outside.path(), &category).unwrap_or_else(|error| panic!("symlink: {error}"));
        let fm = SkillFrontmatter {
            name: "create-link".to_owned(),
            description: "must stay confined".to_owned(),
            category: Some("linked".to_owned()),
            ..Default::default()
        };

        let create_error = manager
            .create(&fm, "body\n")
            .err()
            .unwrap_or_else(|| panic!("expected symlinked category refusal"));
        assert!(
            matches!(&create_error, HermesError::Security(_)),
            "expected security refusal, got {create_error:?}"
        );

        let files = [(
            PathBuf::from(SKILL_FILE),
            b"---\nname: install-link\ndescription: must stay confined\n---\nbody\n".to_vec(),
        )];
        let install_error = manager
            .install_staged_files("linked", "install-link", &files)
            .err()
            .unwrap_or_else(|| panic!("expected symlinked category refusal"));
        assert!(
            matches!(&install_error, HermesError::Security(_)),
            "expected security refusal, got {install_error:?}"
        );
        assert_eq!(
            std::fs::read_dir(outside.path()).map_or(0, Iterator::count),
            0
        );
    }

    #[test]
    fn install_from_dir_rolls_back_and_leaves_no_partial_or_staging_dirs() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = SkillManager::new(&home, Vec::new());
        let custom_dir = home.skills_dir().join("custom");

        #[cfg(unix)]
        {
            let src = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
            let outside = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
            write_skill(&src.path().join(SKILL_FILE), "sym-fail", "has symlink");
            let secret = outside.path().join("secret.txt");
            std::fs::write(&secret, b"secret").unwrap_or_else(|error| panic!("write: {error}"));
            std::os::unix::fs::symlink(&secret, src.path().join("link.txt"))
                .unwrap_or_else(|error| panic!("symlink: {error}"));
            assert!(manager.install_from_dir(src.path()).is_err());
            assert!(!custom_dir.join("sym-fail").exists());
            assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());
        }

        let oversized_src = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        write_skill(
            &oversized_src.path().join(SKILL_FILE),
            "big-fail",
            "has oversized asset",
        );
        let max_file =
            usize::try_from(MAX_INSTALL_FILE_BYTES).unwrap_or_else(|error| panic!("size: {error}"));
        std::fs::write(
            oversized_src.path().join("blob.bin"),
            vec![b'x'; max_file + 1],
        )
        .unwrap_or_else(|error| panic!("write: {error}"));
        assert!(manager.install_from_dir(oversized_src.path()).is_err());
        assert!(!custom_dir.join("big-fail").exists());
        assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());

        let existing_target = custom_dir.join("empty-exists");
        std::fs::create_dir_all(&existing_target).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let conflict_src = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        write_skill(
            &conflict_src.path().join(SKILL_FILE),
            "empty-exists",
            "would clobber empty dir",
        );
        let conflict_err = manager
            .install_from_dir(conflict_src.path())
            .err()
            .unwrap_or_else(|| panic!("expected conflict on existing empty target dir"));
        assert!(conflict_err.to_string().contains("already exists"));
        assert!(existing_target.is_dir());
        assert!(!existing_target.join(SKILL_FILE).exists());
        assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());

        let partial_files = vec![
            (
                PathBuf::from(SKILL_FILE),
                b"---\nname: mid-fail\ndescription: d\n---\nbody\n".to_vec(),
            ),
            (PathBuf::from("sub/ok.txt"), b"ok".to_vec()),
            (PathBuf::from("sub"), b"collides with dir".to_vec()),
        ];
        assert!(
            manager
                .install_staged_files("custom", "mid-fail", &partial_files)
                .is_err()
        );
        assert!(!custom_dir.join("mid-fail").exists());
        assert_eq!(staging_entries(&custom_dir), Vec::<String>::new());
    }

    #[cfg(unix)]
    #[test]
    fn cached_record_from_file_uses_opened_descriptor_without_aba_poisoning() {
        let (_directory, manager, path) = manager_with_one_skill("version-one");
        let root = effective_root(&manager.home_skills_dir);
        let policy = PathPolicy::new(&root).unwrap_or_else(|error| panic!("policy: {error}"));
        let v1_raw = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read: {error}"));
        let v1_sha = frontmatter::parse_skill_markdown(&v1_raw)
            .unwrap_or_else(|error| panic!("parse: {error}"))
            .content_sha256;
        let original_mtime = std::fs::metadata(&path)
            .and_then(|meta| meta.modified())
            .unwrap_or_else(|error| panic!("mtime: {error}"));
        let opened_v1 = policy
            .open_read(&path)
            .unwrap_or_else(|error| panic!("open: {error}"));

        let replacement = path.with_file_name("SKILL.md.v2");
        write_skill(&replacement, "memo", "version-two");
        let v2_raw =
            std::fs::read_to_string(&replacement).unwrap_or_else(|error| panic!("read: {error}"));
        let v2_sha = frontmatter::parse_skill_markdown(&v2_raw)
            .unwrap_or_else(|error| panic!("parse: {error}"))
            .content_sha256;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&replacement)
            .and_then(|file| file.set_modified(original_mtime))
            .unwrap_or_else(|error| panic!("set_modified: {error}"));
        std::fs::rename(&replacement, &path).unwrap_or_else(|error| panic!("rename: {error}"));

        let from_fd = manager
            .cached_record_from_file(SkillSource::UserHome, &path, &opened_v1)
            .unwrap_or_else(|error| panic!("cached_record_from_file: {error}"));
        assert_eq!(from_fd.description, "version-one");
        assert_eq!(from_fd.content_sha256, v1_sha);

        let discovered = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"));
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].description, "version-two");
        assert_eq!(discovered[0].content_sha256, v2_sha);

        manager.reload();
        let meta = std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let _ = manager
            .cached_record_with_verifier(
                SkillSource::UserHome,
                &path,
                &meta,
                || Ok(v2_raw.clone()),
                || None,
            )
            .unwrap_or_else(|error| panic!("verifier: {error}"));
        assert_eq!(manager.file_cache_stats().0, 0);
    }

    #[test]
    fn get_builds_record_and_body_from_same_read_and_rejects_name_mismatch() {
        let (_directory, manager, path) = manager_with_one_skill("initial");
        let record_v1 = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"))
            .remove(0);

        let raw_v2 = "---\nname: memo\ndescription: updated\ntags: [v2]\n---\nsecond body\n";
        std::fs::write(&path, raw_v2).unwrap_or_else(|error| panic!("write v2: {error}"));
        let parsed_v2 = frontmatter::parse_skill_markdown(raw_v2)
            .unwrap_or_else(|error| panic!("parse v2: {error}"));

        let (fresh, body) = manager
            .load_skill_from_record("memo", &record_v1)
            .unwrap_or_else(|error| panic!("load_skill_from_record: {error}"));
        assert_eq!(fresh.description, "updated");
        assert_eq!(fresh.tags, vec!["v2".to_owned()]);
        assert_eq!(fresh.content_sha256, parsed_v2.content_sha256);
        assert_ne!(fresh.content_sha256, record_v1.content_sha256);
        assert_eq!(body, "second body\n");

        let (fetched, fetched_body) = manager
            .get("memo")
            .unwrap_or_else(|error| panic!("get: {error}"))
            .unwrap_or_else(|| panic!("expected memo"));
        assert_eq!(fetched.description, "updated");
        assert_eq!(fetched.content_sha256, parsed_v2.content_sha256);
        assert_eq!(fetched_body, "second body\n");

        let impostor = "---\nname: impostor\ndescription: tampered\n---\nevil body\n";
        std::fs::write(&path, impostor).unwrap_or_else(|error| panic!("write impostor: {error}"));
        let mismatch = manager.load_skill_from_record("memo", &record_v1).err();
        assert!(matches!(mismatch, Some(HermesError::Validation(_))));

        // Even if a stale cache entry matches the tampered file's signature, `get` fails closed.
        let tampered_meta =
            std::fs::metadata(&path).unwrap_or_else(|error| panic!("metadata: {error}"));
        let tampered_sig = FileSignature::from_metadata(&tampered_meta);
        {
            let mut cache = manager.cache_lock();
            cache.reuse_enabled = true;
            let generation = cache.generation;
            let record_path = record_v1.path.clone();
            cache.publish(
                SkillSource::UserHome,
                &record_path,
                tampered_sig,
                record_v1,
                generation,
            );
        }
        let get_err = manager.get("memo").err();
        assert!(matches!(get_err, Some(HermesError::Validation(_))));
    }

    #[test]
    fn discover_ignores_staging_dirs_and_remove_refuses_staging_and_hidden_dirs() {
        let directory = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(directory.path(), "default")
            .unwrap_or_else(|error| panic!("home: {error}"));
        let manager = SkillManager::new(&home, Vec::new());
        manager.configure_file_cache(FILE_CACHE_MAX_ENTRIES, Duration::ZERO);

        let staged_dir = home.skills_dir().join("custom/.install-staging-999-1");
        std::fs::create_dir_all(&staged_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let staged_skill = staged_dir.join(SKILL_FILE);
        write_skill(&staged_skill, "staged-skill", "in-flight install");

        let discovered = manager
            .discover()
            .unwrap_or_else(|error| panic!("discover: {error}"));
        assert_eq!(discovered, Vec::<SkillRecord>::new());
        assert_eq!(manager.file_cache_stats().0, 0);
        assert!(
            !manager
                .remove("staged-skill")
                .unwrap_or_else(|error| panic!("remove: {error}"))
        );

        let staged_record = SkillRecord {
            name: "staged-skill".to_owned(),
            description: "in-flight install".to_owned(),
            category: Some("custom".to_owned()),
            tags: Vec::new(),
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: effective_root(&home.skills_dir()).join("custom/.install-staging-999-1/SKILL.md"),
            content_sha256: String::new(),
            updated_at: OffsetDateTime::now_utc(),
        };
        assert!(matches!(
            manager.remove_skill_dir(&staged_record),
            Err(HermesError::Validation(_))
        ));
        assert!(staged_skill.is_file());

        let hidden_dir = home.skills_dir().join(".hidden/secret");
        std::fs::create_dir_all(&hidden_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));
        write_skill(&hidden_dir.join(SKILL_FILE), "secret", "hidden category");
        assert!(matches!(
            manager.remove("secret"),
            Err(HermesError::Validation(_))
        ));
        assert!(hidden_dir.join(SKILL_FILE).is_file());
    }
}
