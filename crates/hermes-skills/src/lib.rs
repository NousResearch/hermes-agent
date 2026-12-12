//! `hermes-skills`: an `agentskills.io`-compatible Skill Manager and
//! autonomous learning-loop curator for the Hermes agent workspace.
//!
//! The crate is organized around three invariants:
//!
//! - **Confined lifecycle** — every skill read is confined with
//!   [`hermes_security::PathPolicy`], and every mutation (create, patch,
//!   remove, install) is restricted to the user's `<HERMES_HOME>/skills`
//!   tree, rejecting symlinks and traversal.
//! - **Deterministic catalog** — discovery is de-duplicated by name with
//!   `UserHome` winning over `Project` > `Bundled` > `Optional` and sorted by
//!   name, so the compact catalog index rendered for the system prompt is
//!   byte-stable.
//! - **Prompt-caching safety** — skill invocations (`/<skill-name> ...`) are
//!   rendered into the *user* message channel via
//!   [`build_user_message_injection`] and never mutate the system prompt.
//!
//! The autonomous learning loop is driven by [`LearningCurator`], which nudges
//! the agent to capture reusable workflows as skills without ever injecting
//! anything into the system prompt.

#![forbid(unsafe_code)]

pub mod curator;
pub mod error;
pub mod frontmatter;
pub mod injection;
pub mod registry;

pub use curator::{LearningCurator, LearningNudgeConfig};
pub use error::SkillError;
pub use frontmatter::{ParsedSkill, SkillFrontmatter, parse_skill_markdown, render_skill_markdown};
pub use injection::{SkillInjection, build_user_message_injection, parse_slash_skill};
pub use registry::{SkillManager, SkillRecord, SkillSource};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};

    use hermes_core::{HermesError, HermesHome};
    use tempfile::tempdir;

    fn fm(name: &str, description: &str) -> SkillFrontmatter {
        SkillFrontmatter {
            name: name.to_owned(),
            description: description.to_owned(),
            ..Default::default()
        }
    }

    fn write_skill(root: &Path, skill_fm: &SkillFrontmatter, body: &str) -> PathBuf {
        let category = skill_fm
            .category
            .clone()
            .unwrap_or_else(|| "custom".to_owned());
        let skill_dir = root.join(category).join(&skill_fm.name);
        fs::create_dir_all(&skill_dir).unwrap();
        let path = skill_dir.join("SKILL.md");
        fs::write(&path, render_skill_markdown(skill_fm, body).unwrap()).unwrap();
        path
    }

    fn manager_with(home_dir: &Path, extra_roots: Vec<(SkillSource, PathBuf)>) -> SkillManager {
        let home = HermesHome::new(home_dir, "default").unwrap();
        SkillManager::new(&home, extra_roots)
    }

    // ------------------------------------------------------------------
    // frontmatter: parsing, validation, rendering
    // ------------------------------------------------------------------

    #[test]
    fn parse_extracts_frontmatter_and_body() {
        let raw = "---\nname: deploy\ndescription: Ship the stack.\nversion: 1.2.0\nauthor: ops\ntags:\n  - k8s\n  - ops\ncategory: infrastructure\ntriggers:\n  - ship it\n---\nRun the deployment.\n";
        let parsed = parse_skill_markdown(raw).unwrap();
        assert_eq!(parsed.frontmatter.name, "deploy");
        assert_eq!(parsed.frontmatter.description, "Ship the stack.");
        assert_eq!(parsed.frontmatter.version.as_deref(), Some("1.2.0"));
        assert_eq!(parsed.frontmatter.author.as_deref(), Some("ops"));
        assert_eq!(
            parsed.frontmatter.tags,
            vec!["k8s".to_owned(), "ops".to_owned()]
        );
        assert_eq!(
            parsed.frontmatter.category.as_deref(),
            Some("infrastructure")
        );
        assert_eq!(parsed.frontmatter.triggers, vec!["ship it".to_owned()]);
        assert_eq!(parsed.body, "Run the deployment.\n");
        assert_eq!(parsed.content_sha256.len(), 64);
    }

    #[test]
    fn parse_missing_optional_fields_defaults_cleanly() {
        let raw = "---\nname: bare\ndescription: Just the basics.\n---\nBody only.\n";
        let parsed = parse_skill_markdown(raw).unwrap();
        assert_eq!(parsed.frontmatter.name, "bare");
        assert_eq!(parsed.frontmatter.version, None);
        assert_eq!(parsed.frontmatter.author, None);
        assert_eq!(parsed.frontmatter.category, None);
        assert_eq!(parsed.frontmatter.tags, Vec::<String>::new());
        assert_eq!(parsed.frontmatter.triggers, Vec::<String>::new());
        assert_eq!(parsed.body, "Body only.\n");
    }

    #[test]
    fn parse_rejects_invalid_name_slugs() {
        for bad in ["Bad-Name", "9/lives", "-lead", "_lead", "has space", "über"] {
            let raw = format!("---\nname: {bad}\ndescription: d\n---\nbody\n");
            assert!(parse_skill_markdown(&raw).is_err(), "name '{bad}' rejected");
        }
        let too_long = "a".repeat(65);
        let raw = format!("---\nname: {too_long}\ndescription: d\n---\nbody\n");
        assert!(parse_skill_markdown(&raw).is_err());
        // 64 chars (1 + 63) is exactly at the limit.
        let ok = "a".repeat(64);
        let raw = format!("---\nname: {ok}\ndescription: d\n---\nbody\n");
        assert!(parse_skill_markdown(&raw).is_ok());
    }

    #[test]
    fn parse_rejects_empty_name_and_description() {
        assert!(parse_skill_markdown("---\ndescription: d\n---\nbody\n").is_err());
        assert!(parse_skill_markdown("---\nname: \"\"\ndescription: d\n---\nbody\n").is_err());
        assert!(parse_skill_markdown("---\nname: ok\ndescription: \"\"\n---\nbody\n").is_err());
        assert!(parse_skill_markdown("---\nname: ok\ndescription: \"   \"\n---\nbody\n").is_err());
    }

    #[test]
    fn parse_rejects_document_without_frontmatter() {
        assert!(parse_skill_markdown("no frontmatter here").is_err());
        assert!(parse_skill_markdown("").is_err());
        assert!(parse_skill_markdown("-- \nname: x\n").is_err());
    }

    #[test]
    fn parse_rejects_unterminated_frontmatter() {
        assert!(parse_skill_markdown("---\nname: x\ndescription: d\n").is_err());
        assert!(parse_skill_markdown("---\n").is_err());
    }

    #[test]
    fn parse_content_sha256_is_stable_and_content_addressed() {
        let raw = "---\nname: same\ndescription: d\n---\nbody\n";
        let a = parse_skill_markdown(raw).unwrap();
        let b = parse_skill_markdown(raw).unwrap();
        assert_eq!(a.content_sha256, b.content_sha256);
        let other = parse_skill_markdown("---\nname: same\ndescription: d\n---\nbody2\n").unwrap();
        assert_ne!(a.content_sha256, other.content_sha256);
    }

    #[test]
    fn render_roundtrips_frontmatter_and_body() {
        let skill_fm = SkillFrontmatter {
            name: "round-trip".to_owned(),
            description: "Desc with: special # chars".to_owned(),
            version: Some("2.0.0".to_owned()),
            author: None,
            tags: vec!["a".to_owned(), "b".to_owned()],
            category: Some("ops".to_owned()),
            triggers: vec!["go now".to_owned()],
        };
        let rendered = render_skill_markdown(&skill_fm, "The body.\n").unwrap();
        let parsed = parse_skill_markdown(&rendered).unwrap();
        assert_eq!(parsed.frontmatter, skill_fm);
        assert_eq!(parsed.body, "The body.\n");
        assert_eq!(parsed.content_sha256.len(), 64);
    }

    #[test]
    fn render_is_deterministic_and_validates() {
        let skill_fm = fm("deterministic", "Same bytes every time.");
        let a = render_skill_markdown(&skill_fm, "b").unwrap();
        let b = render_skill_markdown(&skill_fm, "b").unwrap();
        assert_eq!(a, b);
        assert!(a.starts_with("---\n"));
        assert!(a.contains("\n---\nb"));

        let mut bad = fm("bad-desc", "d");
        bad.description = "   ".to_owned();
        assert!(render_skill_markdown(&bad, "b").is_err());
        let bad_name = fm("Bad Name", "d");
        assert!(render_skill_markdown(&bad_name, "b").is_err());
    }

    // ------------------------------------------------------------------
    // registry: discovery, precedence, get, search
    // ------------------------------------------------------------------

    #[test]
    fn discover_dedups_by_name_userhome_over_bundled() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        let project = tempdir().unwrap();
        write_skill(
            &home_dir.path().join("skills"),
            &fm("shared", "User wins."),
            "user",
        );
        write_skill(bundled.path(), &fm("shared", "Bundled loses."), "bundled");
        write_skill(
            bundled.path(),
            &fm("only-bundled", "Just bundled."),
            "bundled",
        );
        write_skill(
            project.path(),
            &fm("shared", "Project beats bundled."),
            "project",
        );

        let manager = manager_with(
            home_dir.path(),
            vec![
                (SkillSource::Project, project.path().to_path_buf()),
                (SkillSource::Bundled, bundled.path().to_path_buf()),
            ],
        );
        let records = manager.discover().unwrap();
        assert_eq!(records.len(), 2);
        let shared = records.iter().find(|r| r.name == "shared").unwrap();
        assert_eq!(shared.source, SkillSource::UserHome);
        assert!(shared.path.starts_with(home_dir.path().join("skills")));
        assert!(shared.description.contains("User wins."));
        let only = records.iter().find(|r| r.name == "only-bundled").unwrap();
        assert_eq!(only.source, SkillSource::Bundled);
    }

    #[test]
    fn discover_project_overrides_bundled_when_no_user_copy() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        let project = tempdir().unwrap();
        write_skill(bundled.path(), &fm("build", "Bundled build."), "bundled");
        write_skill(project.path(), &fm("build", "Project build."), "project");

        let manager = manager_with(
            home_dir.path(),
            vec![
                (SkillSource::Bundled, bundled.path().to_path_buf()),
                (SkillSource::Project, project.path().to_path_buf()),
            ],
        );
        let records = manager.discover().unwrap();
        let build = records.iter().find(|r| r.name == "build").unwrap();
        assert_eq!(build.source, SkillSource::Project);
        assert_eq!(build.description, "Project build.");
    }

    #[test]
    fn discover_is_sorted_by_name_and_deterministic() {
        let home_dir = tempdir().unwrap();
        let home_skills = home_dir.path().join("skills");
        for name in ["zebra", "alpha", "mid-way", "0numeric"] {
            write_skill(&home_skills, &fm(name, "d"), "b");
        }
        let manager = manager_with(home_dir.path(), vec![]);
        let names: Vec<String> = manager
            .discover()
            .unwrap()
            .into_iter()
            .map(|r| r.name)
            .collect();
        assert_eq!(names, vec!["0numeric", "alpha", "mid-way", "zebra"]);
    }

    #[test]
    fn get_returns_record_and_full_body() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        manager
            .create(&fm("fetch-it", "Fetch things."), "## Steps\n1. Do it\n")
            .unwrap();
        let (record, body) = manager.get("fetch-it").unwrap().unwrap();
        assert_eq!(record.name, "fetch-it");
        assert_eq!(record.source, SkillSource::UserHome);
        assert_eq!(body, "## Steps\n1. Do it\n");
        assert!(manager.get("missing-skill").unwrap().is_none());
    }

    #[test]
    fn search_ranks_exact_name_over_prefix_over_tag() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        manager
            .create(&fm("deploy", "Ship the stack."), "b")
            .unwrap();
        let mut tagged = fm("rollback", "Roll back the deploy.");
        tagged.tags = vec!["deploy".to_owned()];
        manager.create(&tagged, "b").unwrap();
        manager
            .create(&fm("deploy-check", "Verify deploys."), "b")
            .unwrap();
        manager
            .create(&fm("unrelated", "Nothing to see."), "b")
            .unwrap();

        let names: Vec<String> = manager
            .search("deploy")
            .unwrap()
            .into_iter()
            .map(|r| r.name)
            .collect();
        assert_eq!(names, vec!["deploy", "deploy-check", "rollback"]);
    }

    #[test]
    fn search_is_case_insensitive_and_handles_empty_or_missing() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        let mut ops = fm("rollback", "Roll back safely.");
        ops.tags = vec!["Ops".to_owned()];
        manager.create(&ops, "b").unwrap();
        manager.create(&fm("deploy", "Ship it."), "b").unwrap();

        let hits = manager.search("OPS").unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].name, "rollback");
        assert_eq!(
            manager.search("nomatch-here").unwrap(),
            Vec::<SkillRecord>::new()
        );
        let all = manager.search("   ").unwrap();
        assert_eq!(all.len(), 2);
        let names: Vec<String> = all.into_iter().map(|r| r.name).collect();
        assert_eq!(names, vec!["deploy", "rollback"]);
    }

    // ------------------------------------------------------------------
    // registry: create / patch / remove lifecycle
    // ------------------------------------------------------------------

    #[test]
    fn create_writes_under_category_and_is_discoverable() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);

        let mut categorized = fm("db-migrate", "Migrate the database.");
        categorized.category = Some("data".to_owned());
        let record = manager.create(&categorized, "migrate body").unwrap();
        assert_eq!(record.source, SkillSource::UserHome);
        assert_eq!(
            record.path,
            home_dir
                .path()
                .join("skills")
                .join("data")
                .join("db-migrate")
                .join("SKILL.md")
        );
        assert!(record.path.is_file());

        let plain = manager
            .create(&fm("scratch", "Scratch work."), "b")
            .unwrap();
        assert_eq!(
            plain.path,
            home_dir
                .path()
                .join("skills")
                .join("custom")
                .join("scratch")
                .join("SKILL.md")
        );
        assert_eq!(manager.discover().unwrap().len(), 2);
    }

    #[test]
    fn create_refuses_overwrite_and_invalid_category() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        manager.create(&fm("dupe", "first"), "b").unwrap();
        let err = manager.create(&fm("dupe", "second"), "b").unwrap_err();
        assert!(err.to_string().contains("already exists"));

        let mut bad_category = fm("weird-cat", "d");
        bad_category.category = Some("Not A Slug!".to_owned());
        assert!(manager.create(&bad_category, "b").is_err());
        // Nothing partial may be left behind by the failed create.
        assert!(!home_dir.path().join("skills").join("Not A Slug!").exists());
    }

    #[test]
    fn create_allows_shadowing_bundled_skill() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        write_skill(bundled.path(), &fm("shared", "Bundled copy."), "bundled");
        let manager = manager_with(
            home_dir.path(),
            vec![(SkillSource::Bundled, bundled.path().to_path_buf())],
        );
        let record = manager.create(&fm("shared", "User copy."), "user").unwrap();
        assert_eq!(record.source, SkillSource::UserHome);
        let shared = manager
            .discover()
            .unwrap()
            .into_iter()
            .find(|r| r.name == "shared")
            .unwrap();
        assert_eq!(shared.description, "User copy.");
    }

    #[test]
    fn patch_replaces_unique_text_and_updates_digest() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        let created = manager
            .create(
                &fm("fixme", "Fix things."),
                "Before: OLD STEP\nAfter: keep\n",
            )
            .unwrap();
        let old_sha = created.content_sha256;

        let patched = manager.patch("fixme", "OLD STEP", "NEW STEP").unwrap();
        assert_ne!(patched.content_sha256, old_sha);
        assert_eq!(patched.description, "Fix things.");
        let (_, body) = manager.get("fixme").unwrap().unwrap();
        assert_eq!(body, "Before: NEW STEP\nAfter: keep\n");
        // The temp file must not linger next to the skill document.
        let dir = patched.path.parent().unwrap();
        let entries: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["SKILL.md".to_owned()]);
    }

    #[test]
    fn patch_refuses_missing_or_ambiguous_text() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        manager
            .create(&fm("twice", "d"), "one X two X three\n")
            .unwrap();
        let err = manager.patch("twice", "NOT PRESENT", "n").unwrap_err();
        assert!(err.to_string().contains("not found"));
        let err = manager.patch("twice", "X", "Y").unwrap_err();
        assert!(err.to_string().contains("ambiguous"));
        let err = manager.patch("twice", "", "Y").unwrap_err();
        assert!(err.to_string().contains("must not be empty"));
        // Unmodified on every refusal.
        let (_, body) = manager.get("twice").unwrap().unwrap();
        assert_eq!(body, "one X two X three\n");
    }

    #[test]
    fn patch_refuses_unknown_and_read_only_skills() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        write_skill(bundled.path(), &fm("builtin", "Bundled skill."), "b");
        let manager = manager_with(
            home_dir.path(),
            vec![(SkillSource::Bundled, bundled.path().to_path_buf())],
        );
        let err = manager.patch("builtin", "b", "c").unwrap_err();
        assert!(err.to_string().contains("read-only"));
        let err = manager.patch("ghost", "b", "c").unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));
    }

    #[test]
    fn remove_deletes_user_skill_and_is_idempotent() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        let record = manager.create(&fm("zap-me", "d"), "b").unwrap();
        let skill_dir = record.path.parent().unwrap().to_path_buf();

        assert!(manager.remove("zap-me").unwrap());
        assert!(!skill_dir.exists());
        assert!(!manager.remove("zap-me").unwrap());
        assert!(manager.get("zap-me").unwrap().is_none());
    }

    #[test]
    fn remove_refuses_bundled_and_root_deletion() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        write_skill(bundled.path(), &fm("builtin", "Bundled skill."), "b");
        let manager = manager_with(
            home_dir.path(),
            vec![(SkillSource::Bundled, bundled.path().to_path_buf())],
        );
        let err = manager.remove("builtin").unwrap_err();
        assert!(err.to_string().contains("read-only"));
        // A SKILL.md planted directly in the skills root must not let remove
        // delete the root itself.
        let skills_root = home_dir.path().join("skills");
        fs::create_dir_all(&skills_root).unwrap();
        fs::write(
            skills_root.join("SKILL.md"),
            render_skill_markdown(&fm("rooted", "Planted at root."), "b").unwrap(),
        )
        .unwrap();
        let err = manager.remove("rooted").unwrap_err();
        assert!(err.to_string().contains("refusing"));
        assert!(skills_root.is_dir());
    }

    // ------------------------------------------------------------------
    // registry: install_from_dir
    // ------------------------------------------------------------------

    #[test]
    fn install_from_dir_copies_tree_and_rejects_conflicts() {
        let home_dir = tempdir().unwrap();
        let src = tempdir().unwrap();
        let mut installed = fm("bundle", "Bundled skill pack.");
        installed.category = Some("packs".to_owned());
        fs::write(
            src.path().join("SKILL.md"),
            render_skill_markdown(&installed, "run the bundle\n").unwrap(),
        )
        .unwrap();
        fs::create_dir_all(src.path().join("scripts")).unwrap();
        fs::write(src.path().join("scripts/run.sh"), b"echo bundled\n").unwrap();

        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        let record = manager.install_from_dir(src.path()).unwrap();
        assert_eq!(record.name, "bundle");
        assert_eq!(record.source, SkillSource::UserHome);
        assert_eq!(
            record.path,
            home_dir
                .path()
                .join("skills")
                .join("packs")
                .join("bundle")
                .join("SKILL.md")
        );
        let copied = fs::read_to_string(
            home_dir
                .path()
                .join("skills")
                .join("packs")
                .join("bundle")
                .join("scripts")
                .join("run.sh"),
        )
        .unwrap();
        assert_eq!(copied, "echo bundled\n");
        let (_, body) = manager.get("bundle").unwrap().unwrap();
        assert_eq!(body, "run the bundle\n");

        let err = manager.install_from_dir(src.path()).unwrap_err();
        assert!(err.to_string().contains("already exists"));
    }

    #[test]
    fn install_from_dir_requires_skill_md_and_valid_document() {
        let home_dir = tempdir().unwrap();
        let src = tempdir().unwrap();
        fs::create_dir_all(src.path().join("assets")).unwrap();
        fs::write(src.path().join("assets/logo.bin"), b"\x00\x01").unwrap();

        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        let err = manager.install_from_dir(src.path()).unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));

        fs::write(src.path().join("SKILL.md"), "not frontmatter").unwrap();
        assert!(manager.install_from_dir(src.path()).is_err());
    }

    #[test]
    fn install_from_dir_rejects_symlinks() {
        let home_dir = tempdir().unwrap();
        let src = tempdir().unwrap();
        let outside = tempdir().unwrap();
        fs::write(
            src.path().join("SKILL.md"),
            render_skill_markdown(&fm("linked", "Has a symlink."), "b").unwrap(),
        )
        .unwrap();
        #[cfg(unix)]
        {
            fs::write(outside.path().join("secret.txt"), b"secret").unwrap();
            std::os::unix::fs::symlink(
                outside.path().join("secret.txt"),
                src.path().join("leak.txt"),
            )
            .unwrap();
            let home = HermesHome::new(home_dir.path(), "default").unwrap();
            let manager = SkillManager::new(&home, vec![]);
            let err = manager.install_from_dir(src.path()).unwrap_err();
            assert!(err.to_string().contains("symlink"));
            assert!(
                !home_dir
                    .path()
                    .join("skills")
                    .join("custom")
                    .join("linked")
                    .exists()
            );
        }
    }

    // ------------------------------------------------------------------
    // registry: catalog index and JSON export
    // ------------------------------------------------------------------

    #[test]
    fn catalog_index_is_deterministic_and_caps_items() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        let mut first = fm("alpha", "First skill description.");
        first.tags = vec!["one".to_owned(), "two".to_owned()];
        manager.create(&first, "b").unwrap();
        manager
            .create(&fm("beta", "Second skill description."), "b")
            .unwrap();

        let a = manager.render_catalog_index(50).unwrap();
        let b = manager.render_catalog_index(50).unwrap();
        assert_eq!(a, b);
        assert!(a.starts_with("## Skills (2)\n"));
        assert!(a.contains("- alpha [one, two]: First skill description.\n"));
        assert!(a.contains("- beta: Second skill description.\n"));

        let capped = manager.render_catalog_index(1).unwrap();
        assert!(capped.contains("- alpha"));
        assert!(!capped.contains("- beta"));
        assert!(capped.contains("... and 1 more\n"));

        // Volatile fields (path, digest, timestamp) must stay out of the index.
        assert!(!a.contains("SKILL.md"));
        let home_path = home_dir.path().display().to_string();
        assert!(!a.contains(&home_path));
    }

    #[test]
    fn export_catalog_json_roundtrips_records() {
        let home_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(&home, vec![]);
        let mut tagged = fm("json-me", "Serializable skill.");
        tagged.tags = vec!["serde".to_owned()];
        manager.create(&tagged, "b").unwrap();

        let exported = manager.export_catalog_json().unwrap();
        let back: Vec<SkillRecord> = serde_json::from_str(&exported).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].name, "json-me");
        assert_eq!(back[0].tags, vec!["serde".to_owned()]);
        assert_eq!(back[0].source, SkillSource::UserHome);
        assert!(back[0].path.ends_with("SKILL.md"));
        assert!(back[0].updated_at <= chrono::Utc::now());
        let single = back[0].to_json().unwrap();
        assert!(single.contains("\"json-me\""));
    }

    // ------------------------------------------------------------------
    // injection: slash invocations in the user channel
    // ------------------------------------------------------------------

    #[test]
    fn parse_slash_skill_extracts_name_and_task() {
        assert_eq!(
            parse_slash_skill("/deploy fix the build"),
            Some(("deploy", "fix the build"))
        );
        assert_eq!(parse_slash_skill("/deploy"), Some(("deploy", "")));
        assert_eq!(
            parse_slash_skill("  /summarize   this doc  "),
            Some(("summarize", "this doc"))
        );
        assert_eq!(parse_slash_skill("/9lives run"), Some(("9lives", "run")));
        assert_eq!(parse_slash_skill("/sh-out_1 x"), Some(("sh-out_1", "x")));
        assert_eq!(parse_slash_skill("deploy fix"), None);
        assert_eq!(parse_slash_skill("/"), None);
        assert_eq!(parse_slash_skill("//bad"), None);
        assert_eq!(parse_slash_skill("/bad!name x"), None);
        assert_eq!(parse_slash_skill(""), None);
    }

    #[test]
    fn build_user_message_injection_renders_delimited_context() {
        let record = SkillRecord {
            name: "deploy".to_owned(),
            description: "Ship the stack.".to_owned(),
            category: None,
            tags: Vec::new(),
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: PathBuf::from("/skills/ops/deploy/SKILL.md"),
            content_sha256: "0f".repeat(32),
            updated_at: chrono::Utc::now(),
        };
        let injection = build_user_message_injection(&record, "BODY INSTRUCTIONS", "ship it now");
        assert_eq!(injection.skill_name, "deploy");
        assert_eq!(
            injection.rendered_user_message,
            "<skill_context name=\"deploy\">\nBODY INSTRUCTIONS\n</skill_context>\n\nship it now"
        );
    }

    // ------------------------------------------------------------------
    // curator: learning-loop nudge cadence
    // ------------------------------------------------------------------

    #[test]
    fn curator_nudge_cadence_and_cooldown() {
        let mut curator = LearningCurator::new(LearningNudgeConfig {
            min_tool_calls: 3,
            min_turns_between_nudges: 2,
        });
        assert_eq!(curator.turns_since_nudge(), 0);
        // Turn 1: busy but still inside the cooldown window.
        assert!(!curator.should_nudge(3, false));
        // Turn 2: cooled down and busy.
        assert!(curator.should_nudge(3, false));
        curator.record_nudge();
        assert_eq!(curator.turns_since_nudge(), 0);
        // Turn 1 after the nudge: cooldown restarts.
        assert!(!curator.should_nudge(9, false));
        // Turn 2: cooled but not busy enough.
        assert!(!curator.should_nudge(1, false));
        // Turn 3: cooled and an error recovery makes the turn nudge-worthy.
        assert!(curator.should_nudge(1, true));
    }

    #[test]
    fn curator_requires_activity_even_when_cooled() {
        let mut curator = LearningCurator::new(LearningNudgeConfig {
            min_tool_calls: 5,
            min_turns_between_nudges: 1,
        });
        assert!(!curator.should_nudge(0, false));
        assert!(!curator.should_nudge(4, false));
        assert!(curator.should_nudge(5, false));
        assert!(curator.should_nudge(0, true));
    }

    #[test]
    fn curator_defaults_and_hint_text() {
        let curator = LearningCurator::default();
        let config = LearningNudgeConfig::default();
        assert_eq!(curator.turns_since_nudge(), 0);
        assert!(config.min_tool_calls >= 1);
        assert!(config.min_turns_between_nudges >= 1);
        let hint = curator.render_nudge_hint();
        assert_ne!(hint, "");
        assert!(hint.contains("skill"));
    }

    // ------------------------------------------------------------------
    // error taxonomy
    // ------------------------------------------------------------------

    #[test]
    fn skill_error_converts_to_hermes_error_variants() {
        let err = HermesError::from(SkillError::NotFound("ghost".to_owned()));
        assert!(matches!(err, HermesError::NotFound(_)));
        let err = HermesError::from(SkillError::Security("blocked".to_owned()));
        assert!(matches!(err, HermesError::Security(_)));
        let err = HermesError::from(SkillError::Io(std::io::Error::other("disk")));
        assert!(matches!(err, HermesError::Io(_)));
        let err = HermesError::from(SkillError::Conflict("dupe".to_owned()));
        assert!(err.to_string().contains("dupe"));
        let err = HermesError::from(SkillError::Validation("bad".to_owned()));
        assert!(matches!(err, HermesError::Validation(_)));
        let err = HermesError::from(SkillError::Frontmatter("fm".to_owned()));
        assert!(matches!(err, HermesError::Serialization(_)));
        let err = HermesError::from(SkillError::Yaml(
            serde_yaml_ng::from_str::<String>(": :").unwrap_err(),
        ));
        assert!(matches!(err, HermesError::Serialization(_)));
    }

    #[test]
    fn crate_version_is_exposed() {
        assert_ne!(CRATE_VERSION, "");
        assert_eq!(CRATE_VERSION, env!("CARGO_PKG_VERSION"));
    }
}
