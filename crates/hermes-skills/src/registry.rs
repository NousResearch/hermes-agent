//! Multi-root skill registry: discovery, precedence resolution, search, and
//! the full create/patch/remove/install lifecycle for user skills.
//!
//! Discovery walks every configured root with `walkdir`, confines each read
//! with a `PathPolicy` rooted at the containing skill root, and de-duplicates
//! by skill name with `UserHome` winning over `Project` > `Bundled` >
//! `Optional`. All mutating operations are strictly confined to the user's
//! `<HERMES_HOME>/skills` tree and refuse symlinked or traversing paths.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
#[cfg(unix)]
use std::time::UNIX_EPOCH;
use std::time::{Duration, SystemTime};

use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesHome, HermesResult};
use hermes_security::PathPolicy;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::error::SkillError;
use crate::frontmatter::{self, ParsedSkill, SkillFrontmatter};

/// Canonical filename of a skill document inside its skill directory.
const SKILL_FILE: &str = "SKILL.md";

/// Category directory used when a skill has no explicit category.
const DEFAULT_CATEGORY_DIR: &str = "custom";

/// Description budget (chars) per entry in the compact catalog index.
const INDEX_DESC_MAX_CHARS: usize = 110;

/// Maximum number of path-scoped stat, digest, and parsed-record entries retained by one registry.
const FILE_CACHE_MAX_ENTRIES: usize = 2_048;

/// Very large documents are parsed fresh rather than retained in the cache.
const FILE_CACHE_MAX_DOCUMENT_BYTES: u64 = 256 * 1024;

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

    fn updated_at(self) -> DateTime<Utc> {
        self.modified.map_or_else(Utc::now, DateTime::<Utc>::from)
    }
}

#[derive(Debug)]
struct FileCacheEntry {
    signature: FileSignature,
    record: SkillRecord,
}

type FileCacheKey = (SkillSource, PathBuf);

#[derive(Debug)]
struct SkillFileCache {
    entries: HashMap<FileCacheKey, FileCacheEntry>,
    lru: VecDeque<FileCacheKey>,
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
            lru: VecDeque::new(),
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
        if !self.reuse_enabled || self.generation != generation || self.max_entries == 0 {
            return;
        }
        let key = (source, path.to_path_buf());
        if !self.entries.contains_key(&key) {
            while self.entries.len() >= self.max_entries {
                let Some(oldest) = self.lru.pop_front() else {
                    break;
                };
                self.entries.remove(&oldest);
            }
        }
        self.entries
            .insert(key.clone(), FileCacheEntry { signature, record });
        self.touch(&key);
    }

    fn touch(&mut self, key: &FileCacheKey) {
        if let Some(index) = self.lru.iter().position(|cached| cached == key) {
            self.lru.remove(index);
        }
        self.lru.push_back(key.clone());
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
    pub updated_at: DateTime<Utc>,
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
        }
    }

    /// Clear cached skill records across clones and advance the generation so
    /// reads started before this reload cannot publish stale entries afterward.
    pub fn reload(&self) {
        let mut cache = self.cache_lock();
        cache.entries.clear();
        cache.lru.clear();
        cache.generation = cache.generation.wrapping_add(1);
    }

    fn cache_lock(&self) -> MutexGuard<'_, SkillFileCache> {
        match self.file_cache.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn cached_record_with_reader<F>(
        &self,
        source: SkillSource,
        path: &Path,
        metadata: &std::fs::Metadata,
        read: F,
    ) -> HermesResult<SkillRecord>
    where
        F: FnOnce() -> std::io::Result<String>,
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
        let unchanged_after_read = std::fs::symlink_metadata(path)
            .is_ok_and(|current| FileSignature::from_metadata(&current) == signature);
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
        for (source, root) in &self.roots {
            let eff_root = effective_root(root);
            if !eff_root.is_dir() {
                tracing::debug!(root = %eff_root.display(), source = ?source, "skill root missing; skipping");
                continue;
            }
            tracing::trace!(root = %eff_root.display(), "scanning skill root");
            let policy = PathPolicy::new(&eff_root)?;
            for entry in WalkDir::new(&eff_root).follow_links(false) {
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
                let path = entry.path();
                if let Err(err) = policy.check_read(path) {
                    tracing::warn!(path = %path.display(), error = %err, "refusing unconfined skill read");
                    continue;
                }
                let metadata = match entry.metadata() {
                    Ok(metadata) => metadata,
                    Err(err) => {
                        tracing::warn!(path = %path.display(), error = %err, "skipping unstattable skill file");
                        continue;
                    }
                };
                let record = match self.cached_record_with_reader(*source, path, &metadata, || {
                    std::fs::read_to_string(path)
                }) {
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
        let raw = self.read_raw(&record)?;
        let body = frontmatter::parse_skill_markdown(&raw)?.body;
        Ok(Some((record, body)))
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
        let skill_dir = self
            .home_skills_dir
            .join(category_dir_name(fm)?)
            .join(&fm.name);
        let target = skill_dir.join(SKILL_FILE);
        if self.has_user_skill(&fm.name)? || std::fs::symlink_metadata(&target).is_ok() {
            return Err(HermesError::from(SkillError::Conflict(format!(
                "skill '{}' already exists at {}",
                fm.name,
                target.display()
            ))));
        }
        std::fs::create_dir_all(&skill_dir)?;
        write_file_confined(&self.home_skills_dir, &target, rendered.as_bytes())?;
        tracing::info!(skill = %fm.name, "created user skill");
        Ok(record_from_parsed(
            SkillSource::UserHome,
            target,
            &frontmatter::parse_skill_markdown(&rendered)?,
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
        let raw = self.read_raw(&record)?;
        let occurrences = raw.matches(old_text).count();
        if occurrences == 0 {
            return Err(HermesError::from(SkillError::NotFound(format!(
                "patch target text not found in skill '{name}'"
            ))));
        }
        if occurrences > 1 {
            return Err(HermesError::from(SkillError::Conflict(format!(
                "patch target text is ambiguous: {occurrences} occurrences in skill '{name}'"
            ))));
        }
        let patched = raw.replacen(old_text, new_text, 1);
        let parsed = frontmatter::parse_skill_markdown(&patched)?;
        write_file_confined(&self.home_skills_dir, &record.path, patched.as_bytes())?;
        tracing::info!(skill = %name, "patched user skill");
        Ok(record_from_parsed(
            SkillSource::UserHome,
            record.path,
            &parsed,
        ))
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
        let mut files: Vec<(PathBuf, Vec<u8>)> = Vec::new();
        for entry in WalkDir::new(&src_root).follow_links(false) {
            let entry =
                entry.map_err(|err| SkillError::Io(std::io::Error::other(err.to_string())))?;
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
            if let Err(err) = read_policy.check_read(path) {
                return Err(HermesError::from(SkillError::Security(format!(
                    "refusing unconfined skill source read ({}): {err}",
                    path.display()
                ))));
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
            files.push((relative, std::fs::read(path)?));
        }
        let Some((_, skill_md)) = files.iter().find(|(rel, _)| rel == Path::new(SKILL_FILE)) else {
            return Err(HermesError::from(SkillError::NotFound(format!(
                "skill source has no {SKILL_FILE}: {}",
                source_dir.display()
            ))));
        };
        let raw = std::str::from_utf8(skill_md)
            .map_err(|_| SkillError::Validation(format!("{SKILL_FILE} is not valid UTF-8")))?;
        let parsed = frontmatter::parse_skill_markdown(raw)?;
        let target_root = self
            .home_skills_dir
            .join(category_dir_name(&parsed.frontmatter)?)
            .join(&parsed.frontmatter.name);
        let target_skill_md = target_root.join(SKILL_FILE);
        if self.has_user_skill(&parsed.frontmatter.name)?
            || std::fs::symlink_metadata(&target_skill_md).is_ok()
        {
            return Err(HermesError::from(SkillError::Conflict(format!(
                "skill '{}' already exists at {}",
                parsed.frontmatter.name,
                target_skill_md.display()
            ))));
        }
        std::fs::create_dir_all(&target_root)?;
        for (relative, bytes) in &files {
            let destination = target_root.join(relative);
            if let Some(parent) = destination.parent() {
                std::fs::create_dir_all(parent)?;
            }
            write_file_confined(&self.home_skills_dir, &destination, bytes)?;
        }
        tracing::info!(skill = %parsed.frontmatter.name, "installed user skill from directory");
        Ok(record_from_parsed(
            SkillSource::UserHome,
            target_skill_md,
            &parsed,
        ))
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
            let tags = if record.tags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", record.tags.join(", "))
            };
            let entry = format!(
                "- {}{tags}: {}\n",
                record.name,
                compact_description(&record.description)
            );
            index.push_str(&entry);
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

    /// Read the raw document of an already-discovered record, confined to the
    /// root it was discovered in.
    fn read_raw(&self, record: &SkillRecord) -> HermesResult<String> {
        let Some(root) = self.root_containing(&record.path) else {
            return Err(HermesError::Security(format!(
                "skill path outside all configured roots: {}",
                record.path.display()
            )));
        };
        let policy = PathPolicy::new(&root)?;
        if let Err(err) = policy.check_read(&record.path) {
            return Err(HermesError::Security(format!(
                "refusing unconfined skill read ({}): {err}",
                record.path.display()
            )));
        }
        Ok(std::fs::read_to_string(&record.path)?)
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
        let meta = std::fs::symlink_metadata(skill_dir)?;
        if meta.file_type().is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing to remove symlinked skill directory: {}",
                skill_dir.display()
            )));
        }
        if !meta.is_dir() {
            return Err(HermesError::Validation(format!(
                "skill path is not a directory: {}",
                skill_dir.display()
            )));
        }
        let policy = PathPolicy::new(&home_root)?;
        if let Err(err) = policy.check_write(skill_dir) {
            return Err(HermesError::Security(format!(
                "refusing unconfined skill removal ({}): {err}",
                skill_dir.display()
            )));
        }
        std::fs::remove_dir_all(skill_dir)?;
        Ok(())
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
    updated_at: DateTime<Utc>,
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
fn updated_at_of(path: &Path) -> DateTime<Utc> {
    match std::fs::metadata(path).and_then(|meta| meta.modified()) {
        Ok(modified) => DateTime::<Utc>::from(modified),
        Err(_) => Utc::now(),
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

/// Write `contents` to `target` atomically after a `PathPolicy` write check
/// against `root`. The temp file is a hidden sibling of `target` in the same
/// directory, so discovery (which only matches `SKILL.md` exactly) never
/// observes partial writes.
fn write_file_confined(root: &Path, target: &Path, contents: &[u8]) -> Result<(), SkillError> {
    let policy = PathPolicy::new(root).map_err(|err| {
        SkillError::Security(format!(
            "refusing unconfined skill root ({}): {err}",
            root.display()
        ))
    })?;
    if let Err(err) = policy.check_write(target) {
        return Err(SkillError::Security(format!(
            "refusing unconfined skill write ({}): {err}",
            target.display()
        )));
    }
    let file_name = target.file_name().map_or_else(
        || "skill.part".to_owned(),
        |n| n.to_string_lossy().into_owned(),
    );
    let tmp = target.with_file_name(format!(".{file_name}.tmp"));
    std::fs::write(&tmp, contents)?;
    std::fs::rename(&tmp, target)?;
    Ok(())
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

/// One-line, length-capped description for the compact catalog index.
///
/// Matches upstream `19330eea492` (`str.splitlines()` space-join convention,
/// because no caller or test relies on dropping subsequent lines): every ASCII
/// or Unicode line break (`\n`, `\r`, `\x0b`, `\x0c`, `\x1c`, `\x1d`, `\x1e`,
/// `\u{0085}`, `\u{2028}`, `\u{2029}`, treating `\r\n` as a single break) is
/// replaced with a single ASCII space so no description can inject phantom
/// lines or bullets into the catalog index. Interior non-break whitespace such
/// as `\t` and `\u{00a0}` is preserved, outer whitespace is trimmed, and the
/// output is capped at [`INDEX_DESC_MAX_CHARS`] Unicode scalar values plus
/// `"..."` when longer.
fn compact_description(description: &str) -> String {
    let mut out = String::with_capacity(INDEX_DESC_MAX_CHARS + 3);
    let mut out_chars = 0_usize;
    let mut pending_ws = String::new();
    let mut pending_ws_chars = 0_usize;
    let mut pending_ws_overflowed = false;
    let mut chars = description.chars().peekable();
    while let Some(raw) = chars.next() {
        let ch = if raw == '\r' {
            let _ = chars.next_if_eq(&'\n');
            ' '
        } else if is_line_break(raw) {
            ' '
        } else {
            raw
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

    #[cfg(unix)]
    fn load_record(
        manager: &SkillManager,
        path: &Path,
        reads: &Cell<usize>,
    ) -> HermesResult<SkillRecord> {
        let metadata = std::fs::metadata(path).unwrap_or_else(|error| panic!("metadata: {error}"));
        manager.cached_record_with_reader(SkillSource::UserHome, path, &metadata, || {
            reads.set(reads.get().saturating_add(1));
            std::fs::read_to_string(path)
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
                std::fs::read_to_string(&path)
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
                ))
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

        // Interior tab and NBSP are preserved verbatim.
        assert_eq!(
            compact_description("col1\tcol2\u{00a0}unit"),
            "col1\tcol2\u{00a0}unit"
        );

        // Truncation operates on normalized Unicode scalar values at INDEX_DESC_MAX_CHARS.
        let exact = "é".repeat(INDEX_DESC_MAX_CHARS);
        assert_eq!(compact_description(&format!("  {exact}\r\n")), exact);
        let over = "é".repeat(INDEX_DESC_MAX_CHARS + 5);
        assert_eq!(compact_description(&over), format!("{exact}..."));
    }
}
