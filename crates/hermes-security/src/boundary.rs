//! What an approval card says about the boundary a command runs inside.
//!
//! A backend name alone cannot tell a person whether a command acts on the agent's
//! tool host or on their own computer, whether that backend is reachable, what it
//! can see on disk, or whether it has network. This module derives those facts and
//! labels each one by how it is known:
//!
//! - [`Knowledge::Verified`]: checked live for this call (the local backend is this
//!   very process; a caller may pin a device route it just checked).
//! - [`Knowledge::Configured`]: read from configuration or implied by the backend,
//!   not probed (a volume list, a sandbox that has not been contacted yet).
//! - [`Knowledge::Unknown`]: no fact is available (a plugin backend, an unreadable
//!   configuration, or an extra argument whose reach cannot be listed).
//! - [`Knowledge::Unavailable`]: the requested backend is not reachable right now.
//!   Nothing falls back to another backend; the card says so and stops there.
//!
//! Only availability is ever checked live. Files and network facts are labelled
//! configured or unknown, never verified, because nothing probes them.

use serde::{Deserialize, Serialize};

/// The most container-side mounts a compact summary draws.
///
/// Explicit writable mounts lead the list, followed by explicit read-only mounts.
/// Automatic mounts trail both groups so explicit access remains visible under the cap.
pub const MAX_DISPLAY_MOUNTS: usize = 12;

const TOOL_HOST_LABEL: &str = "tool_host";
const DEVICE_HOST_LABEL: &str = "device";
const HERMES_CONTAINER_HOME: &str = "/root/.hermes";
const NO_FALLBACK_NOTE: &str = "Not reachable; it will not run elsewhere.";

const HOST_CWD_FALLBACK_MOUNTS: [&str; 3] = ["/host-cwd", "/host-cwd-2", "/host-cwd-3"];
const CACHE_SUBPATHS: [&str; 13] = [
    "cache/documents",
    "cache/images",
    "cache/audio",
    "cache/videos",
    "cache/screenshots",
    "cache/web",
    "cache/delegation",
    "cache/spillover",
    "cache/pruned",
    "cache/generated",
    "images",
    "attachments",
    "composer-pastes",
];

/// How a boundary fact is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Knowledge {
    /// Checked live for this call.
    Verified,
    /// Read from configuration or implied by the backend, not probed.
    Configured,
    /// No fact is available.
    Unknown,
    /// The requested backend is not reachable right now.
    Unavailable,
}

/// The network reach configured for a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NetworkPolicy {
    /// Network access is disabled.
    Off,
    /// The backend has its ordinary, sandboxed network.
    On,
    /// The command reaches the network without a sandbox limit.
    Unrestricted,
    /// The backend's egress rules are not readable.
    Unknown,
}

/// One container-side mount target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountInfo {
    /// Container-side path the mount exposes. Host paths are never included.
    pub target: String,
    /// Whether writes through this mount are refused.
    pub read_only: bool,
    /// Whether the backend adds this mount itself rather than a configured volume.
    pub automatic: bool,
}

impl MountInfo {
    /// Creates a mount description.
    pub fn new(target: impl Into<String>, read_only: bool, automatic: bool) -> Self {
        Self {
            target: target.into(),
            read_only,
            automatic,
        }
    }

    /// Creates an automatic read-only mount.
    pub fn automatic_read_only(target: impl Into<String>) -> Self {
        Self::new(target, true, true)
    }

    /// The container-side path.
    pub fn path(&self) -> &str {
        &self.target
    }

    /// Whether writes through this mount are refused.
    pub const fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Whether the backend adds this mount itself.
    pub const fn is_automatic(&self) -> bool {
        self.automatic
    }

    /// Whether an explicit user configuration requested this mount.
    pub const fn is_explicit(&self) -> bool {
        !self.automatic
    }

    /// Whether this is an automatic read-only mount.
    ///
    /// These are the entries a display cap may drop first.
    pub const fn is_automatic_read_only(&self) -> bool {
        self.automatic && self.read_only
    }

    fn display_label(&self) -> String {
        if self.read_only {
            let target = &self.target;
            format!("{target} (read-only)")
        } else {
            self.target.clone()
        }
    }
}

/// The facts an approval card shows about where a command runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryFacts {
    /// The requested backend name, preserved as supplied.
    pub env_type: String,
    /// Whether the command acts on the agent's tool host or the user's computer.
    pub host_label: String,
    /// How the backend's availability is known.
    pub availability: Knowledge,
    /// The backend's network reach.
    pub network: NetworkPolicy,
    /// Container-side mount targets; host paths are never included.
    pub mounts: Vec<MountInfo>,
    /// Whether the backend also reaches files on the agent's host.
    pub host_access: bool,
    /// Neutral notes about facts the backend cannot report.
    pub notes: Vec<String>,
}

impl BoundaryFacts {
    /// The mounts a compact summary draws, capped at [`MAX_DISPLAY_MOUNTS`].
    ///
    /// Explicit writable, explicit read-only, and automatic mounts form separate
    /// tiers, in that order, before the cap is applied. Relative order is preserved.
    pub fn display_mounts(&self) -> Vec<&MountInfo> {
        let mut ordered = Vec::with_capacity(self.mounts.len());
        ordered.extend(
            self.mounts
                .iter()
                .filter(|mount| mount.is_explicit() && !mount.is_read_only()),
        );
        ordered.extend(
            self.mounts
                .iter()
                .filter(|mount| mount.is_explicit() && mount.is_read_only()),
        );
        ordered.extend(self.mounts.iter().filter(|mount| mount.is_automatic()));
        ordered.truncate(MAX_DISPLAY_MOUNTS);
        ordered
    }

    /// How many mounts the display cap leaves out.
    pub fn hidden_mount_count(&self) -> usize {
        self.mounts.len().saturating_sub(MAX_DISPLAY_MOUNTS)
    }
}

/// The `docker_*` terminal settings the boundary summary reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DockerBoundaryConfig {
    /// Explicit `host:container[:mode]` volume bindings.
    pub docker_volumes: Vec<String>,
    /// Additional container arguments; `-v`, `--volume`, and `--mount` are read.
    pub docker_extra_args: Vec<String>,
    /// Whether the container has its ordinary network.
    pub docker_network: bool,
    /// Whether the sandbox keeps `/root` and `/workspace` across commands.
    pub container_persistent: bool,
    /// Host working directory to expose at `/workspace` when non-empty.
    pub cwd: String,
}

impl Default for DockerBoundaryConfig {
    fn default() -> Self {
        Self {
            docker_volumes: Vec::new(),
            docker_extra_args: Vec::new(),
            docker_network: true,
            container_persistent: true,
            cwd: String::new(),
        }
    }
}

#[derive(Debug)]
struct ExtraArgs {
    mounts: Vec<MountInfo>,
    mounts_known: bool,
    network: Option<NetworkPolicy>,
    network_known: bool,
}

impl Default for ExtraArgs {
    fn default() -> Self {
        Self {
            mounts: Vec::new(),
            mounts_known: true,
            network: None,
            network_known: true,
        }
    }
}

enum ParsedMount<'a> {
    Target { target: &'a str, read_only: bool },
    Skip,
    Unreadable,
}

struct VolumeSpec<'a> {
    target: &'a str,
    read_only: bool,
}

/// Derives the boundary facts an approval card shows for `env_type`.
///
/// `docker` carries the container settings when they could be read; `None` means
/// the terminal configuration was unreadable, so container files and network are
/// unknown. `has_host_access` marks a Docker sandbox that also reaches the agent
/// host. `live_availability` pins the availability a caller just checked; an
/// [`Knowledge::Unavailable`] override never falls back to another backend.
pub fn derive_boundary_facts(
    env_type: &str,
    docker: Option<&DockerBoundaryConfig>,
    has_host_access: bool,
    live_availability: Option<Knowledge>,
) -> BoundaryFacts {
    let facts = match env_type {
        "" | "local" => BoundaryFacts {
            env_type: env_type.to_owned(),
            host_label: TOOL_HOST_LABEL.to_owned(),
            availability: live_availability.unwrap_or(Knowledge::Verified),
            network: NetworkPolicy::Unrestricted,
            mounts: vec![MountInfo::new("/", false, false)],
            host_access: false,
            notes: Vec::new(),
        },
        "device" => device_facts(env_type, live_availability),
        "docker" => docker_facts(env_type, docker, has_host_access, live_availability),
        "ssh" => BoundaryFacts {
            env_type: env_type.to_owned(),
            host_label: TOOL_HOST_LABEL.to_owned(),
            availability: live_availability.unwrap_or(Knowledge::Configured),
            network: NetworkPolicy::Unknown,
            mounts: vec![MountInfo::new("/", false, false)],
            host_access: false,
            notes: vec!["The SSH host's network policy is not reported.".to_owned()],
        },
        "modal" | "managed_modal" | "daytona" | "vercel_sandbox" => {
            remote_sandbox_facts(env_type, live_availability.unwrap_or(Knowledge::Configured))
        }
        _ => BoundaryFacts {
            env_type: env_type.to_owned(),
            host_label: TOOL_HOST_LABEL.to_owned(),
            availability: live_availability.unwrap_or(Knowledge::Unknown),
            network: NetworkPolicy::Unknown,
            mounts: Vec::new(),
            host_access: false,
            notes: vec!["The backend does not report its files or network policy.".to_owned()],
        },
    };
    with_unavailable_note(facts)
}

fn device_facts(env_type: &str, live_availability: Option<Knowledge>) -> BoundaryFacts {
    let availability = live_availability.unwrap_or(Knowledge::Unknown);
    let notes = if live_availability.is_none() {
        vec!["The device route has not been checked.".to_owned()]
    } else {
        Vec::new()
    };
    BoundaryFacts {
        env_type: env_type.to_owned(),
        host_label: DEVICE_HOST_LABEL.to_owned(),
        availability,
        network: NetworkPolicy::Unrestricted,
        mounts: vec![MountInfo::new("/", false, false)],
        host_access: false,
        notes,
    }
}

fn remote_sandbox_facts(env_type: &str, availability: Knowledge) -> BoundaryFacts {
    BoundaryFacts {
        env_type: env_type.to_owned(),
        host_label: TOOL_HOST_LABEL.to_owned(),
        availability,
        network: NetworkPolicy::Unknown,
        mounts: Vec::new(),
        host_access: false,
        notes: vec![
            "The sandbox has not been contacted; its files and network are not reported."
                .to_owned(),
        ],
    }
}

fn docker_facts(
    env_type: &str,
    config: Option<&DockerBoundaryConfig>,
    has_host_access: bool,
    live_availability: Option<Knowledge>,
) -> BoundaryFacts {
    let availability = live_availability.unwrap_or(Knowledge::Configured);
    let Some(config) = config else {
        return BoundaryFacts {
            env_type: env_type.to_owned(),
            host_label: TOOL_HOST_LABEL.to_owned(),
            availability,
            network: NetworkPolicy::Unknown,
            mounts: Vec::new(),
            host_access: has_host_access,
            notes: vec!["The container configuration could not be read.".to_owned()],
        };
    };

    let extra = parse_extra_args(&config.docker_extra_args);
    let network = docker_network_policy(config, &extra);
    let mut notes = Vec::new();
    let mounts = if extra.mounts_known {
        docker_mounts(config, &extra)
    } else {
        None
    };
    let mounts = if let Some(mounts) = mounts {
        mounts
    } else {
        notes.push("Additional container access cannot be listed.".to_owned());
        Vec::new()
    };
    if !extra.network_known {
        notes.push(
            "The container's network arguments are ambiguous; its egress policy cannot be read."
                .to_owned(),
        );
    }

    BoundaryFacts {
        env_type: env_type.to_owned(),
        host_label: TOOL_HOST_LABEL.to_owned(),
        availability,
        network,
        mounts,
        host_access: has_host_access,
        notes,
    }
}

fn with_unavailable_note(mut facts: BoundaryFacts) -> BoundaryFacts {
    if facts.availability == Knowledge::Unavailable {
        facts.notes.push(NO_FALLBACK_NOTE.to_owned());
    }
    facts
}

fn parse_extra_args(args: &[String]) -> ExtraArgs {
    let mut extra = ExtraArgs::default();
    let mut network_seen = false;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let attached_short_mount = arg
            .strip_prefix("-v")
            .filter(|value| !value.is_empty() && !value.starts_with('='));
        let (flag, inline_value) = if let Some(value) = attached_short_mount {
            ("-v", Some(value))
        } else if let Some((flag, value)) = arg.split_once('=') {
            (flag, Some(value))
        } else {
            (arg.as_str(), None)
        };

        if is_unlisted_access_flag(flag) {
            extra.mounts_known = false;
            if inline_value.is_none() && flag != "--privileged" && index + 1 < args.len() {
                index += 1;
            }
        } else if is_combined_short_mount(arg) {
            extra.mounts_known = false;
        } else if is_mount_flag(flag) {
            let value = following_value(args, index, inline_value);
            if inline_value.is_none() && value.is_some() {
                index += 1;
            }
            match parse_mount_target(flag, value) {
                ParsedMount::Target { target, read_only } => {
                    extra.mounts.push(MountInfo::new(target, read_only, false));
                }
                ParsedMount::Skip => {}
                ParsedMount::Unreadable => extra.mounts_known = false,
            }
        } else if is_network_flag(flag) {
            let value = following_value(args, index, inline_value);
            if inline_value.is_none() && value.is_some() {
                index += 1;
            }
            if network_seen {
                extra.network_known = false;
                extra.network = None;
            } else {
                network_seen = true;
                let mode = value.map(str::trim).filter(|mode| {
                    !mode.is_empty() && !mode.starts_with('-') && !mode.contains(':')
                });
                if let Some(mode) = mode {
                    extra.network = Some(network_policy_for_mode(mode));
                } else {
                    extra.network_known = false;
                    extra.network = None;
                }
            }
        }
        index += 1;
    }
    extra
}

fn following_value<'a>(
    args: &'a [String],
    index: usize,
    inline_value: Option<&'a str>,
) -> Option<&'a str> {
    inline_value.or_else(|| args.get(index + 1).map(String::as_str))
}

fn is_unlisted_access_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--privileged"
            | "--volumes-from"
            | "--device"
            | "--pid"
            | "--cap-add"
            | "--security-opt"
            | "--userns"
            | "--ipc"
            | "--uts"
            | "--cgroupns"
            | "--device-cgroup-rule"
    )
}

fn is_combined_short_mount(arg: &str) -> bool {
    arg.starts_with('-')
        && !arg.starts_with("--")
        && !arg.starts_with("-v")
        && arg.len() > 2
        && arg.as_bytes()[1..].contains(&b'v')
}

fn is_mount_flag(flag: &str) -> bool {
    matches!(flag, "-v" | "--volume" | "--mount")
}

fn is_network_flag(flag: &str) -> bool {
    matches!(flag, "--network" | "--net")
}

fn network_policy_for_mode(mode: &str) -> NetworkPolicy {
    match mode {
        "none" => NetworkPolicy::Off,
        "host" => NetworkPolicy::Unrestricted,
        _ => NetworkPolicy::On,
    }
}

fn parse_mount_target<'a>(flag: &str, value: Option<&'a str>) -> ParsedMount<'a> {
    let Some(value) = value.filter(|value| !value.is_empty()) else {
        return ParsedMount::Unreadable;
    };
    if flag != "--mount" {
        let Some(spec) = parse_volume_spec(value) else {
            return ParsedMount::Unreadable;
        };
        return ParsedMount::Target {
            target: spec.target,
            read_only: spec.read_only,
        };
    }

    let mut target = None;
    let mut mount_type = None;
    let mut read_only = None;
    for field in value.split(',') {
        let (key, field_value) = field.split_once('=').unwrap_or((field, ""));
        match key {
            "type" => mount_type = Some(field_value),
            "target" | "dst" | "destination" => target = Some(field_value),
            "readonly" | "ro" => {
                let Some(parsed) = parse_mount_read_only(field_value) else {
                    return ParsedMount::Unreadable;
                };
                if read_only.is_some_and(|previous| previous != parsed) {
                    return ParsedMount::Unreadable;
                }
                read_only = Some(parsed);
            }
            _ => {}
        }
    }
    if mount_type == Some("tmpfs") {
        return ParsedMount::Skip;
    }
    let Some(target) = target else {
        return ParsedMount::Unreadable;
    };
    if !target.starts_with('/') || target.chars().any(char::is_control) {
        return ParsedMount::Unreadable;
    }
    ParsedMount::Target {
        target,
        read_only: read_only.unwrap_or(false),
    }
}

fn parse_mount_read_only(value: &str) -> Option<bool> {
    match value {
        "" | "1" | "true" => Some(true),
        "0" | "false" => Some(false),
        _ => None,
    }
}

fn parse_volume_spec(spec: &str) -> Option<VolumeSpec<'_>> {
    if spec.chars().any(char::is_control) {
        return None;
    }
    let spec = spec.trim();
    if spec.is_empty() {
        return None;
    }
    let parts: Vec<&str> = spec.split(':').collect();
    let windows_drive = parts
        .first()
        .is_some_and(|part| part.len() == 1 && part.as_bytes()[0].is_ascii_alphabetic());
    let max_parts = if windows_drive { 4 } else { 3 };
    if parts.len() < 2 || parts.len() > max_parts {
        return None;
    }
    let last = *parts.last()?;
    let (target_index, mode) = if last.starts_with('/') {
        (parts.len() - 1, "")
    } else {
        let index = parts.len().checked_sub(2)?;
        let candidate = parts.get(index)?;
        if !candidate.starts_with('/') {
            return None;
        }
        (index, last)
    };
    let target = *parts.get(target_index)?;
    if target.len() <= 1 || !target.starts_with('/') || target.chars().any(char::is_control) {
        return None;
    }
    let host = parts.get(..target_index)?.join(":");
    if host.is_empty() {
        return None;
    }
    let read_only = parse_volume_mode(mode)?;
    Some(VolumeSpec { target, read_only })
}

fn parse_volume_mode(mode: &str) -> Option<bool> {
    if mode.is_empty() {
        return Some(false);
    }
    let mut read_only = false;
    let mut read_write = false;
    for option in mode.split(',') {
        match option {
            "ro" | "readonly" => read_only = true,
            "rw" => read_write = true,
            "z" | "Z" | "shared" | "slave" | "private" | "rshared" | "rslave" | "rprivate"
            | "delegated" | "cached" | "consistent" | "nocopy" => {}
            _ => return None,
        }
    }
    if read_only && read_write {
        None
    } else {
        Some(read_only)
    }
}

fn normalize_mount_target(target: &str) -> &str {
    let trimmed = target.trim_end_matches('/');
    if trimmed.is_empty() { "/" } else { trimmed }
}

fn container_mount_taken(specs: &[String], extra: &ExtraArgs, mount: &str) -> bool {
    let wanted = normalize_mount_target(mount);
    specs
        .iter()
        .filter_map(|spec| parse_volume_spec(spec.as_str()))
        .any(|parsed| normalize_mount_target(parsed.target) == wanted)
        || extra
            .mounts
            .iter()
            .any(|parsed| normalize_mount_target(&parsed.target) == wanted)
}

fn free_host_cwd_mount(specs: &[String], extra: &ExtraArgs) -> &'static str {
    HOST_CWD_FALLBACK_MOUNTS
        .iter()
        .copied()
        .find(|candidate| !container_mount_taken(specs, extra, candidate))
        .unwrap_or(HOST_CWD_FALLBACK_MOUNTS[2])
}

fn docker_mounts(config: &DockerBoundaryConfig, extra: &ExtraArgs) -> Option<Vec<MountInfo>> {
    let mut mounts = Vec::new();
    if !config.cwd.trim().is_empty() {
        let target = if container_mount_taken(&config.docker_volumes, extra, "/workspace") {
            free_host_cwd_mount(&config.docker_volumes, extra)
        } else {
            "/workspace"
        };
        mounts.push(MountInfo::new(target, false, false));
    }
    for spec in &config.docker_volumes {
        let parsed = parse_volume_spec(spec)?;
        mounts.push(MountInfo::new(parsed.target, parsed.read_only, false));
    }
    mounts.extend(extra.mounts.iter().cloned());

    let automatic = automatic_readonly_mounts(config.container_persistent);
    if config.container_persistent {
        for directory in ["/root", "/workspace"] {
            if !mounts
                .iter()
                .chain(automatic.iter())
                .any(|mount| normalize_mount_target(&mount.target) == directory)
            {
                mounts.push(MountInfo::new(directory, false, true));
            }
        }
    }
    mounts.extend(automatic);
    Some(mounts)
}

fn automatic_readonly_mounts(include_caches: bool) -> Vec<MountInfo> {
    let mut targets = Vec::with_capacity(if include_caches { 14 } else { 1 });
    targets.push(format!("{HERMES_CONTAINER_HOME}/skills"));
    if include_caches {
        targets.extend(
            CACHE_SUBPATHS
                .iter()
                .map(|subpath| format!("{HERMES_CONTAINER_HOME}/{subpath}")),
        );
    }
    targets
        .into_iter()
        .map(MountInfo::automatic_read_only)
        .collect()
}

fn docker_network_policy(config: &DockerBoundaryConfig, extra: &ExtraArgs) -> NetworkPolicy {
    if !extra.network_known {
        return NetworkPolicy::Unknown;
    }
    if let Some(policy) = extra.network {
        if !config.docker_network && policy != NetworkPolicy::Off {
            return NetworkPolicy::Unknown;
        }
        return policy;
    }
    if config.docker_network {
        NetworkPolicy::On
    } else {
        NetworkPolicy::Off
    }
}

/// Formats boundary facts as concise, neutral plain text.
///
/// Mounts are capped at [`MAX_DISPLAY_MOUNTS`] and a `"+N more"` footer counts the
/// entries left out. Host paths, backend implementation names, and configuration
/// keys never appear.
pub fn format_boundary_summary(facts: &BoundaryFacts) -> String {
    let host = host_description(facts);
    let availability = availability_label(facts.availability);
    let files = files_description(facts);
    let network = network_label(facts.network);

    let mut lines = Vec::with_capacity(4 + facts.notes.len());
    lines.push(format!("Runs on: {host}"));
    lines.push(format!("Availability: {availability}"));
    lines.push(format!("Files: {files}"));
    lines.push(format!("Network: {network}"));
    for note in &facts.notes {
        lines.push(format!("Note: {note}"));
    }
    for line in &mut lines {
        line.retain(|character| !character.is_control());
    }
    lines.join("\n")
}

fn host_description(facts: &BoundaryFacts) -> &'static str {
    match (facts.env_type.as_str(), facts.host_label.as_str()) {
        (_, "device") => "your computer",
        ("" | "local", _) => "this process",
        ("ssh", _) => "the agent's SSH host",
        ("docker", _) => "the agent's tool host",
        ("modal" | "managed_modal" | "daytona" | "vercel_sandbox", _) => "a remote sandbox",
        _ => "an unrecognized backend",
    }
}

fn availability_label(availability: Knowledge) -> &'static str {
    match availability {
        Knowledge::Verified => "verified",
        Knowledge::Configured => "configured",
        Knowledge::Unknown => "unknown",
        Knowledge::Unavailable => "unavailable; it will not run elsewhere",
    }
}

fn network_label(network: NetworkPolicy) -> &'static str {
    match network {
        NetworkPolicy::Off => "off",
        NetworkPolicy::On => "on",
        NetworkPolicy::Unrestricted => "unrestricted",
        NetworkPolicy::Unknown => "unknown",
    }
}

fn files_description(facts: &BoundaryFacts) -> String {
    if facts.host_label == DEVICE_HOST_LABEL {
        return "the whole device filesystem".to_owned();
    }
    if matches!(facts.env_type.as_str(), "" | "local" | "ssh") {
        return "the whole host filesystem".to_owned();
    }

    let displayed = facts.display_mounts();
    if displayed.is_empty() {
        return if facts.host_access {
            "host access granted".to_owned()
        } else {
            "not reported".to_owned()
        };
    }

    let labels: Vec<String> = displayed
        .iter()
        .map(|mount| mount.display_label())
        .collect();
    let mut text = labels.join(", ");
    let hidden = facts.hidden_mount_count();
    if hidden > 0 {
        text = format!("{text}, +{hidden} more");
    }
    if facts.host_access {
        text = format!("{text} (plus host access)");
    }
    text
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn config_with_args(args: &[&str], persistent: bool) -> DockerBoundaryConfig {
        DockerBoundaryConfig {
            docker_extra_args: args.iter().map(|arg| (*arg).to_owned()).collect(),
            container_persistent: persistent,
            ..DockerBoundaryConfig::default()
        }
    }

    fn targets(facts: &BoundaryFacts) -> Vec<&str> {
        facts
            .mounts
            .iter()
            .map(|mount| mount.target.as_str())
            .collect()
    }

    #[test]
    fn local_device_and_ssh_report_their_scope() {
        let local = derive_boundary_facts("", None, false, None);
        assert_eq!(local.host_label, "tool_host");
        assert_eq!(local.availability, Knowledge::Verified);
        assert_eq!(local.network, NetworkPolicy::Unrestricted);
        assert_eq!(targets(&local), vec!["/"]);
        assert!(!local.host_access);

        let alias = derive_boundary_facts("local", None, false, Some(Knowledge::Configured));
        assert_eq!(alias.availability, Knowledge::Configured);
        assert_eq!(
            format_boundary_summary(&alias),
            "Runs on: this process\nAvailability: configured\nFiles: the whole host filesystem\nNetwork: unrestricted"
        );

        let device = derive_boundary_facts("device", None, false, None);
        assert_eq!(device.host_label, "device");
        assert_eq!(device.availability, Knowledge::Unknown);
        assert_eq!(device.network, NetworkPolicy::Unrestricted);
        assert_eq!(targets(&device), vec!["/"]);
        assert_eq!(
            derive_boundary_facts("device", None, false, Some(Knowledge::Verified)).availability,
            Knowledge::Verified
        );
        let unavailable =
            derive_boundary_facts("device", None, false, Some(Knowledge::Unavailable));
        assert_eq!(unavailable.availability, Knowledge::Unavailable);
        assert!(format_boundary_summary(&unavailable).contains("unavailable"));

        let ssh = derive_boundary_facts("ssh", None, false, None);
        assert_eq!(ssh.host_label, "tool_host");
        assert_eq!(ssh.availability, Knowledge::Configured);
        assert_eq!(ssh.network, NetworkPolicy::Unknown);
        assert_eq!(targets(&ssh), vec!["/"]);
        assert_eq!(ssh.mounts[0].target, "/");
    }

    #[test]
    fn remote_sandboxes_are_configured_but_not_probed() {
        for env_type in ["modal", "managed_modal", "daytona", "vercel_sandbox"] {
            let facts = derive_boundary_facts(env_type, None, false, None);
            assert_eq!(facts.availability, Knowledge::Configured);
            assert_eq!(facts.network, NetworkPolicy::Unknown);
            assert_eq!(facts.mounts.len(), 0);
            assert_eq!(facts.host_label, "tool_host");
            assert!(!facts.host_access);
            assert_eq!(facts.notes.len(), 1);
        }

        let plugin = derive_boundary_facts("my_plugin_backend", None, false, None);
        assert_eq!(plugin.availability, Knowledge::Unknown);
        assert_eq!(plugin.network, NetworkPolicy::Unknown);
        assert_eq!(plugin.mounts.len(), 0);
        let summary = format_boundary_summary(&plugin);
        assert!(summary.contains("an unrecognized backend"));
        assert!(!summary.contains("my_plugin_backend"));
        assert_eq!(
            derive_boundary_facts(
                "my_plugin_backend",
                None,
                false,
                Some(Knowledge::Configured)
            )
            .availability,
            Knowledge::Configured
        );
    }

    #[test]
    fn docker_defaults_list_persistent_dirs_then_automatic_read_only_mounts() {
        let default = DockerBoundaryConfig::default();
        let facts = derive_boundary_facts("docker", Some(&default), false, None);
        assert_eq!(facts.availability, Knowledge::Configured);
        assert_eq!(facts.network, NetworkPolicy::On);
        assert!(!facts.host_access);
        let names = targets(&facts);
        assert_eq!(names[0], "/root");
        assert_eq!(names[1], "/workspace");
        assert!(facts.mounts.len() > MAX_DISPLAY_MOUNTS);
        assert!(facts.mounts[2].is_automatic_read_only());
        assert_eq!(facts.mounts[2].target, "/root/.hermes/skills");
        assert!(
            facts.mounts[2..]
                .iter()
                .all(MountInfo::is_automatic_read_only)
        );

        let ephemeral = derive_boundary_facts(
            "docker",
            Some(&DockerBoundaryConfig {
                container_persistent: false,
                ..DockerBoundaryConfig::default()
            }),
            false,
            None,
        );
        assert_eq!(targets(&ephemeral), vec!["/root/.hermes/skills"]);
        assert!(ephemeral.mounts[0].is_read_only());
        assert!(ephemeral.mounts[0].is_automatic());

        let host = derive_boundary_facts("docker", Some(&default), true, None);
        assert!(host.host_access);
    }

    #[test]
    fn docker_explicit_and_writable_mounts_lead_under_display_cap() {
        let config = DockerBoundaryConfig {
            docker_volumes: vec![
                "/host/data:/data:ro".to_owned(),
                "/host/out:/out".to_owned(),
            ],
            docker_extra_args: vec![
                "-v".to_owned(),
                "/srv:/srv".to_owned(),
                "--mount".to_owned(),
                "type=bind,src=/opt,dst=/opt".to_owned(),
            ],
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&config), false, None);
        let targets = targets(&facts);
        assert_eq!(targets[0], "/data");
        assert_eq!(targets[1], "/out");
        assert_eq!(targets[2], "/srv");
        assert_eq!(targets[3], "/opt");
        assert_eq!(targets[4], "/root");
        assert_eq!(targets[5], "/workspace");
        assert!(facts.mounts[0].is_read_only());
        assert!(!facts.mounts[1].is_read_only());
        assert!(facts.mounts[1].is_explicit());

        let displayed = facts.display_mounts();
        assert_eq!(displayed.len(), MAX_DISPLAY_MOUNTS);
        let displayed_targets: Vec<&str> = displayed
            .iter()
            .map(|mount| mount.target.as_str())
            .collect();
        for expected in ["/data", "/out", "/srv", "/opt", "/root", "/workspace"] {
            assert!(displayed_targets.contains(&expected), "missing {expected}");
        }
        assert!(
            displayed
                .iter()
                .skip(6)
                .all(|mount| mount.is_automatic_read_only())
        );

        let hidden = facts.hidden_mount_count();
        assert_eq!(hidden, facts.mounts.len() - MAX_DISPLAY_MOUNTS);
        let footer = format!("+{hidden} more");
        assert!(format_boundary_summary(&facts).contains(&footer));

        let manual = BoundaryFacts {
            mounts: vec![
                MountInfo::automatic_read_only("/root/.hermes/cache/documents"),
                MountInfo::new("/data", false, false),
                MountInfo::automatic_read_only("/root/.hermes/skills"),
                MountInfo::new("/root", false, true),
            ],
            ..facts
        };
        let manual_targets: Vec<&str> = manual
            .display_mounts()
            .iter()
            .map(|mount| mount.target.as_str())
            .collect();
        assert_eq!(
            manual_targets,
            vec![
                "/data",
                "/root/.hermes/cache/documents",
                "/root/.hermes/skills",
                "/root"
            ]
        );
    }

    #[test]
    fn writable_mount_leads_twelve_explicit_read_only_mounts_under_cap() {
        let mut mounts = Vec::new();
        for index in 0..12 {
            mounts.push(MountInfo::new(
                format!("/host/read-only-{index}"),
                true,
                false,
            ));
        }
        mounts.push(MountInfo::new("/host/writable", false, false));
        let facts = BoundaryFacts {
            env_type: "docker".to_owned(),
            host_label: TOOL_HOST_LABEL.to_owned(),
            availability: Knowledge::Configured,
            network: NetworkPolicy::On,
            mounts,
            host_access: false,
            notes: Vec::new(),
        };

        let displayed = facts.display_mounts();
        assert_eq!(displayed.len(), MAX_DISPLAY_MOUNTS);
        assert_eq!(displayed[0].target, "/host/writable");
        assert!(!displayed[0].is_read_only());
        assert_eq!(displayed[1].target, "/host/read-only-0");
        assert_eq!(displayed[11].target, "/host/read-only-10");
        assert_eq!(facts.hidden_mount_count(), 1);
        let summary = format_boundary_summary(&facts);
        assert!(summary.contains("Files: /host/writable,"));
        assert!(summary.contains("+1 more"));
        assert!(!summary.contains("/host/read-only-11"));
    }

    #[test]
    fn docker_unlistable_access_flags_fail_closed() {
        let cases: [&[&str]; 5] = [
            &["--privileged"],
            &["--device", "/dev/sda"],
            &["--volumes-from", "other"],
            &["--pid", "host"],
            &["--privileged=true"],
        ];
        for args in cases {
            let config = config_with_args(args, true);
            let facts = derive_boundary_facts("docker", Some(&config), false, None);
            assert_eq!(facts.mounts.len(), 0, "args: {args:?}");
            assert_eq!(facts.network, NetworkPolicy::On);
            assert!(facts.notes.join(" ").contains("cannot be listed"));
        }

        let container = config_with_args(&["--network", "container:db"], false);
        let facts = derive_boundary_facts("docker", Some(&container), false, None);
        assert_eq!(facts.network, NetworkPolicy::Unknown);
        assert_eq!(facts.mounts.len(), 1);
        assert!(facts.mounts[0].is_automatic_read_only());
        assert!(facts.notes.join(" ").contains("egress policy"));

        let missing = derive_boundary_facts("docker", None, true, None);
        assert_eq!(missing.mounts.len(), 0);
        assert_eq!(missing.network, NetworkPolicy::Unknown);
        assert!(missing.host_access);
        assert!(missing.notes.join(" ").contains("could not be read"));
    }

    #[test]
    fn docker_additional_unlisted_access_flags_fail_closed() {
        for flag in [
            "--cap-add",
            "--security-opt",
            "--userns",
            "--ipc",
            "--uts",
            "--cgroupns",
            "--device-cgroup-rule",
        ] {
            let separate = vec![flag.to_owned(), "host".to_owned()];
            let inline = vec![format!("{flag}=host")];
            for docker_extra_args in [separate, inline] {
                let config = DockerBoundaryConfig {
                    docker_extra_args,
                    container_persistent: false,
                    ..DockerBoundaryConfig::default()
                };
                let facts = derive_boundary_facts("docker", Some(&config), false, None);
                assert_eq!(facts.mounts.len(), 0, "flag: {flag}");
                assert!(facts.notes.join(" ").contains("cannot be listed"));
            }
        }
    }

    #[test]
    fn docker_extra_mount_flags_are_parsed_and_graded() {
        let args = [
            "-v",
            "/:/host",
            "--volume=/host/ro:/ro:ro",
            "-v/srv:/srv",
            "--mount",
            "type=bind,source=/host/m,target=/m,readonly",
            "--mount=type=tmpfs,target=/scratch",
            "-v=/opt/a:/a2",
            "--volume",
            "/opt/b:/b2:readonly",
            "--mount=type=bind,src=/opt/c,dst=/c2,ro=true",
            "--mount=type=bind,target=/plain,readonly=false",
        ];
        let config = config_with_args(&args, false);
        let facts = derive_boundary_facts("docker", Some(&config), false, None);
        let targets = targets(&facts);
        assert_eq!(
            targets.get(..8),
            Some(&["/host", "/ro", "/srv", "/m", "/a2", "/b2", "/c2", "/plain"][..])
        );
        assert_eq!(facts.mounts.len(), 9);
        assert!(!facts.mounts[0].is_read_only());
        assert!(facts.mounts[1].is_read_only());
        assert!(!facts.mounts[2].is_read_only());
        assert!(facts.mounts[3].is_read_only());
        assert!(!facts.mounts[4].is_read_only());
        assert!(facts.mounts[5].is_read_only());
        assert!(facts.mounts[6].is_read_only());
        assert!(!facts.mounts[7].is_read_only());
        assert!(facts.mounts[8].is_automatic_read_only());
        let rendered = format_boundary_summary(&facts);
        assert!(!rendered.contains("/home"));
    }

    #[test]
    fn combined_short_mounts_and_option_values_cannot_bypass_parsing() {
        let clusters: [&[&str]; 3] = [&["-dv", "/:/host"], &["-itv", "/:/host"], &["-itv=/:/host"]];
        for args in clusters {
            let config = config_with_args(args, false);
            let facts = derive_boundary_facts("docker", Some(&config), false, None);
            assert_eq!(facts.mounts.len(), 0, "args: {args:?}");
            assert!(facts.notes.join(" ").contains("cannot be listed"));
        }

        let attached = config_with_args(&["-v/host/source:/host/target"], false);
        let facts = derive_boundary_facts("docker", Some(&attached), false, None);
        assert_eq!(targets(&facts)[0], "/host/target");

        let network_value = config_with_args(&["--network", "--privileged"], false);
        let facts = derive_boundary_facts("docker", Some(&network_value), false, None);
        assert_eq!(facts.network, NetworkPolicy::Unknown);
        assert_eq!(facts.mounts.len(), 1);

        let mount_value = config_with_args(&["--volume", "--network=host"], false);
        let facts = derive_boundary_facts("docker", Some(&mount_value), false, None);
        assert_eq!(facts.network, NetworkPolicy::On);
        assert_eq!(facts.mounts.len(), 0);

        let access_value = config_with_args(&["--cap-add", "--net=host"], false);
        let facts = derive_boundary_facts("docker", Some(&access_value), false, None);
        assert_eq!(facts.network, NetworkPolicy::On);
        assert_eq!(facts.mounts.len(), 0);
    }

    #[test]
    fn docker_volume_parsing_rejects_unreadable_binds_and_keeps_windows_targets() {
        let malformed: [&[&str]; 3] = [
            &["-v", "anon"],
            &["--mount", "type=bind,source=/x"],
            &["--mount", "type=bind,target=relative"],
        ];
        for args in malformed {
            let config = config_with_args(args, false);
            let facts = derive_boundary_facts("docker", Some(&config), false, None);
            assert_eq!(facts.mounts.len(), 0, "args: {args:?}");
            assert!(facts.notes.join(" ").contains("cannot be listed"));
        }

        let config = DockerBoundaryConfig {
            docker_volumes: vec![
                r"C:\src\input:/data:ro".to_owned(),
                "D:/out:/out".to_owned(),
            ],
            container_persistent: false,
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&config), false, None);
        let targets = targets(&facts);
        assert_eq!(targets[0], "/data");
        assert_eq!(targets[1], "/out");
        assert!(facts.mounts[0].is_read_only());
        assert!(!facts.mounts[1].is_read_only());
        let summary = format_boundary_summary(&facts);
        assert!(!summary.contains("Alice"));
        assert!(summary.contains("/data (read-only)"));
    }

    #[test]
    fn ambiguous_volume_modes_and_mount_readonly_options_fail_closed() {
        let windows = parse_volume_spec(r"C:\src\input:/data:ro,nocopy").unwrap();
        assert_eq!(windows.target, "/data");
        assert!(windows.read_only);
        for mode in [
            "ro",
            "rw",
            "z",
            "Z",
            "shared",
            "slave",
            "private",
            "rshared",
            "rslave",
            "rprivate",
            "delegated",
            "cached",
            "consistent",
            "nocopy",
            "readonly",
        ] {
            let spec = format!("/host/source:/target:{mode}");
            assert!(parse_volume_spec(&spec).is_some(), "mode: {mode}");
        }

        for spec in [
            "/host/source:/target:ro,rw",
            "/host/source:/target:rw,readonly",
            "/host/source:/target:invalid",
            "/host/source:/target:ro,invalid",
            "/host/source:/target:ro:extra",
            r"1:\src\input:/data:ro",
            r"C:\src\input:/data:ro:extra",
        ] {
            assert!(parse_volume_spec(spec).is_none(), "spec: {spec}");
        }

        for options in [
            "readonly=invalid",
            "ro=invalid",
            "readonly,ro=false",
            "readonly=false,ro",
        ] {
            let value = format!("type=bind,source=/host/source,target=/host/target,{options}");
            let config = DockerBoundaryConfig {
                docker_extra_args: vec!["--mount".to_owned(), value],
                container_persistent: false,
                ..DockerBoundaryConfig::default()
            };
            let facts = derive_boundary_facts("docker", Some(&config), false, None);
            assert_eq!(facts.mounts.len(), 0, "options: {options}");
            assert!(facts.notes.join(" ").contains("cannot be listed"));
        }
    }

    #[test]
    fn malformed_configured_volume_hides_all_container_mounts() {
        let config = DockerBoundaryConfig {
            docker_volumes: vec![
                "/host/good:/host/visible:ro".to_owned(),
                "/host/bad:/host/hidden:ro:extra".to_owned(),
            ],
            cwd: "/host/project".to_owned(),
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&config), false, None);
        assert_eq!(facts.mounts.len(), 0);
        assert!(facts.notes.join(" ").contains("cannot be listed"));
        let summary = format_boundary_summary(&facts);
        assert!(summary.contains("Files: not reported"));
        assert!(!summary.contains("/host/visible"));
        assert!(!summary.contains("/host/project"));
    }

    #[test]
    fn docker_network_modes_are_reported_or_fail_closed() {
        let cases: [(&[&str], NetworkPolicy); 11] = [
            (&["--network=none"], NetworkPolicy::Off),
            (&["--network", "none"], NetworkPolicy::Off),
            (&["--net=none"], NetworkPolicy::Off),
            (&["--net", "host"], NetworkPolicy::Unrestricted),
            (&["--network=host"], NetworkPolicy::Unrestricted),
            (&["--network", "bridge"], NetworkPolicy::On),
            (&["--network=mynet"], NetworkPolicy::On),
            (&["--network", "container:db"], NetworkPolicy::Unknown),
            (&["--network"], NetworkPolicy::Unknown),
            (&["--network=container:db"], NetworkPolicy::Unknown),
            (
                &["--network", "bridge", "--network", "container:db"],
                NetworkPolicy::Unknown,
            ),
        ];
        for (args, expected) in cases {
            let config = config_with_args(args, false);
            let facts = derive_boundary_facts("docker", Some(&config), false, None);
            assert_eq!(facts.network, expected, "args: {args:?}");
        }

        let disabled = DockerBoundaryConfig {
            docker_network: false,
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&disabled), false, None);
        assert_eq!(facts.network, NetworkPolicy::Off);
        assert_eq!(
            derive_boundary_facts(
                "docker",
                Some(&DockerBoundaryConfig::default()),
                false,
                None
            )
            .network,
            NetworkPolicy::On
        );
    }

    #[test]
    fn duplicate_network_flags_fail_closed_even_when_identical() {
        let cases: [&[&str]; 4] = [
            &["--network", "bridge", "--network", "bridge"],
            &["--net=host", "--net=host"],
            &["--network=none", "--net", "none"],
            &["--network=host", "--network=none"],
        ];
        for args in cases {
            let config = config_with_args(args, false);
            let facts = derive_boundary_facts("docker", Some(&config), false, None);
            assert_eq!(facts.network, NetworkPolicy::Unknown, "args: {args:?}");
            assert!(facts.notes.join(" ").contains("egress policy"));
        }
    }

    #[test]
    fn disabled_network_contradicts_non_off_extra_arguments() {
        for args in [&["--network=host"][..], &["--net", "bridge"][..]] {
            let mut config = config_with_args(args, false);
            config.docker_network = false;
            let facts = derive_boundary_facts("docker", Some(&config), false, None);
            assert_eq!(facts.network, NetworkPolicy::Unknown, "args: {args:?}");
        }

        let mut off = config_with_args(&["--network=none"], false);
        off.docker_network = false;
        let facts = derive_boundary_facts("docker", Some(&off), false, None);
        assert_eq!(facts.network, NetworkPolicy::Off);
    }

    #[test]
    fn docker_cwd_mount_moves_aside_when_workspace_is_claimed() {
        let claimed = DockerBoundaryConfig {
            docker_volumes: vec!["/srv:/workspace".to_owned()],
            container_persistent: false,
            cwd: "/host/project".to_owned(),
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&claimed), false, None);
        let first_targets = targets(&facts);
        assert_eq!(first_targets[0], "/host-cwd");
        assert_eq!(first_targets[1], "/workspace");
        assert!(facts.mounts[2].is_automatic_read_only());

        let both = DockerBoundaryConfig {
            docker_volumes: vec!["/srv:/workspace".to_owned(), "/opt:/host-cwd".to_owned()],
            container_persistent: false,
            cwd: "/host/project".to_owned(),
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&both), false, None);
        let second_targets = targets(&facts);
        assert_eq!(second_targets[0], "/host-cwd-2");
        assert_eq!(second_targets[1], "/workspace");
        assert_eq!(second_targets[2], "/host-cwd");

        let extra = DockerBoundaryConfig {
            docker_extra_args: vec![
                "--volume=/host/workspace:/workspace".to_owned(),
                "-v".to_owned(),
                "/host/cwd:/host-cwd".to_owned(),
            ],
            container_persistent: false,
            cwd: "/host/project".to_owned(),
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&extra), false, None);
        let extra_targets = targets(&facts);
        assert_eq!(extra_targets[0], "/host-cwd-2");
        assert_eq!(extra_targets[1], "/workspace");
        assert_eq!(extra_targets[2], "/host-cwd");
    }

    #[test]
    fn control_chars_in_mounts_fail_closed_and_summaries_strip_them() {
        for control in ['\n', '\r', '\0', '\x1b', '\t'] {
            let volume = format!("/host/source:/host/target{control}");
            let mount = format!("type=bind,source=/host/source,target=/host/target{control}");
            for args in [
                vec!["--volume".to_owned(), volume],
                vec!["--mount".to_owned(), mount],
            ] {
                let config = DockerBoundaryConfig {
                    docker_extra_args: args,
                    container_persistent: false,
                    ..DockerBoundaryConfig::default()
                };
                let facts = derive_boundary_facts("docker", Some(&config), false, None);
                assert_eq!(facts.mounts.len(), 0);
                assert!(facts.notes.join(" ").contains("cannot be listed"));
            }
        }

        let config = config_with_args(&[], false);
        let mut facts = derive_boundary_facts("docker", Some(&config), false, None);
        facts.mounts = vec![MountInfo::new(
            "/host/safe\nNetwork: unrestricted\r\x1b[31m",
            false,
            false,
        )];
        facts.notes.push("safe\nNote: spoofed\0".to_owned());
        let summary = format_boundary_summary(&facts);
        assert_eq!(summary.lines().count(), 5);
        assert!(
            summary
                .chars()
                .all(|character| character == '\n' || !character.is_control())
        );
        assert!(!summary.contains("\nNetwork: unrestricted"));
        assert!(!summary.contains("\nNote: spoofed"));
    }

    #[test]
    fn summary_is_concise_capped_and_neutral() {
        let config = DockerBoundaryConfig {
            docker_volumes: (0..12)
                .map(|index| format!("/private/host/{index}:/data/{index}"))
                .collect(),
            container_persistent: false,
            ..DockerBoundaryConfig::default()
        };
        let facts = derive_boundary_facts("docker", Some(&config), false, None);
        assert_eq!(facts.mounts.len(), 13);
        let summary = format_boundary_summary(&facts);
        assert!(summary.contains("Runs on: the agent's tool host"));
        assert!(summary.contains("Availability: configured"));
        assert!(summary.contains("Network: on"));
        assert!(summary.contains("Files: /data/0, /data/1"));
        assert!(summary.contains(", +1 more"));
        assert!(!summary.contains("/private/host"));
        for internal in [
            "docker_extra_args",
            "container_persistent",
            "DockerBoundaryConfig",
            "host_access",
        ] {
            assert!(!summary.contains(internal), "leaked {internal}");
        }

        let local = derive_boundary_facts("local", None, false, None);
        assert!(format_boundary_summary(&local).contains("Runs on: this process"));

        let plugin = derive_boundary_facts("my_plugin_backend", None, false, None);
        let summary = format_boundary_summary(&plugin);
        assert!(summary.contains("Runs on: an unrecognized backend"));
        assert!(!summary.contains("my_plugin_backend"));
    }

    #[test]
    fn knowledge_and_network_policy_serialize_lowercase_and_config_defaults() {
        let knowledge = [
            (Knowledge::Verified, "verified"),
            (Knowledge::Configured, "configured"),
            (Knowledge::Unknown, "unknown"),
            (Knowledge::Unavailable, "unavailable"),
        ];
        for (value, expected) in knowledge {
            assert_eq!(
                serde_json::to_value(value).unwrap(),
                serde_json::json!(expected)
            );
        }
        let network = [
            (NetworkPolicy::Off, "off"),
            (NetworkPolicy::On, "on"),
            (NetworkPolicy::Unrestricted, "unrestricted"),
            (NetworkPolicy::Unknown, "unknown"),
        ];
        for (value, expected) in network {
            assert_eq!(
                serde_json::to_value(value).unwrap(),
                serde_json::json!(expected)
            );
        }

        let config: DockerBoundaryConfig = serde_json::from_str(r#"{"cwd":"/workspace"}"#).unwrap();
        assert!(config.docker_network);
        assert!(config.container_persistent);
        assert_eq!(config.cwd, "/workspace");
        let facts = derive_boundary_facts("docker", Some(&config), false, None);
        let encoded = serde_json::to_string(&facts).unwrap();
        assert!(encoded.contains(r#""availability":"configured""#));
        assert!(encoded.contains(r#""network":"on""#));
    }

    #[test]
    fn unavailable_never_falls_back_for_any_backend() {
        let config = DockerBoundaryConfig::default();
        let cases: [(&str, Option<&DockerBoundaryConfig>); 8] = [
            ("", None),
            ("local", None),
            ("device", None),
            ("docker", Some(&config)),
            ("ssh", None),
            ("modal", None),
            ("daytona", None),
            ("my_plugin_backend", None),
        ];
        for (env_type, docker) in cases {
            let facts =
                derive_boundary_facts(env_type, docker, false, Some(Knowledge::Unavailable));
            assert_eq!(facts.availability, Knowledge::Unavailable);
            let summary = format_boundary_summary(&facts);
            assert!(summary.contains("unavailable"), "{env_type}");
            assert!(!summary.contains("verified"), "{env_type}");
            assert!(!summary.contains("configured"), "{env_type}");
        }
    }
}
