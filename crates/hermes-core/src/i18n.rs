//! Layered YAML i18n catalog resolving profile overlays -> bundled locales -> English fallback.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{HermesError, HermesResult};
use crate::paths::HermesHome;

/// Maximum nesting depth allowed when flattening a YAML locale catalog.
const MAX_LOCALE_DEPTH: usize = 32;
/// Maximum total flattened translation entries allowed across a locale catalog.
const MAX_LOCALE_ENTRIES: usize = 16_384;
/// Maximum flattened dotted-key length in bytes.
const MAX_LOCALE_KEY_BYTES: usize = 512;

/// Flat dotted-key translation catalog.
#[derive(Debug, Clone, Default)]
pub struct I18nCatalog {
    language: String,
    entries: BTreeMap<String, String>,
}

impl I18nCatalog {
    /// Load a layered catalog for `language`, merging bundled `en`, bundled `<lang>`,
    /// and profile overlay `<HERMES_HOME>/locales/<lang>.yaml`.
    pub fn load(
        home: &HermesHome,
        bundled_locales_dir: Option<&Path>,
        language: &str,
    ) -> HermesResult<Self> {
        let lang = normalize_language(language);
        let mut entries = BTreeMap::new();

        if let Some(dir) = bundled_locales_dir {
            merge_yaml_if_exists(&dir.join("en.yaml"), &mut entries)?;
            if lang != "en" {
                merge_yaml_if_exists(&dir.join(format!("{lang}.yaml")), &mut entries)?;
            }
        }
        merge_yaml_if_exists(&home.locales_dir().join("en.yaml"), &mut entries)?;
        if lang != "en" {
            merge_yaml_if_exists(
                &home.locales_dir().join(format!("{lang}.yaml")),
                &mut entries,
            )?;
        }

        Ok(Self {
            language: lang,
            entries,
        })
    }

    /// Active normalized language code.
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Look up `key`, returning the explicit translation if present.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(String::as_str)
    }

    /// Look up `key`, falling back to `key` verbatim if absent.
    pub fn translate<'a>(&'a self, key: &'a str) -> &'a str {
        self.entries.get(key).map_or(key, String::as_str)
    }

    /// Look up `key` and substitute `{name}` placeholders.
    pub fn format(&self, key: &str, vars: &[(&str, &str)]) -> String {
        let mut text = self.translate(key).to_owned();
        for (name, val) in vars {
            text = text.replace(&format!("{{{name}}}"), val);
        }
        text
    }
}

/// Normalize a language identifier (e.g. `fr_FR.UTF-8` -> `fr`, `zh_CN` -> `zh-CN`).
/// Rejects path traversal or non-ASCII tags by falling back to `"en"`.
pub fn normalize_language(raw: &str) -> String {
    let cleaned = raw
        .split('.')
        .next()
        .unwrap_or(raw)
        .trim()
        .replace('_', "-");
    if cleaned.is_empty() {
        return "en".to_owned();
    }
    if cleaned.eq_ignore_ascii_case("zh-cn") {
        return "zh-CN".to_owned();
    }
    let primary = cleaned
        .split('-')
        .next()
        .unwrap_or("en")
        .to_ascii_lowercase();
    if (2..=8).contains(&primary.len()) && primary.bytes().all(|b| b.is_ascii_alphabetic()) {
        primary
    } else {
        "en".to_owned()
    }
}

fn merge_yaml_if_exists(path: &Path, target: &mut BTreeMap<String, String>) -> HermesResult<()> {
    let Some(raw) = crate::paths::read_regular_string_bounded(
        path,
        crate::paths::MAX_YAML_FILE_BYTES,
        "locale file",
    )?
    else {
        return Ok(());
    };
    if raw.trim().is_empty() {
        return Ok(());
    }
    crate::yaml::reject_yaml_aliases(&raw)?;
    let val: serde_yaml_ng::Value = serde_yaml_ng::from_str(&raw)?;
    flatten_yaml("", &val, 0, target)
}

fn flatten_yaml(
    prefix: &str,
    value: &serde_yaml_ng::Value,
    depth: usize,
    out: &mut BTreeMap<String, String>,
) -> HermesResult<()> {
    if depth > MAX_LOCALE_DEPTH {
        return Err(HermesError::Security(format!(
            "locale YAML nesting depth exceeds maximum of {MAX_LOCALE_DEPTH}"
        )));
    }
    match value {
        serde_yaml_ng::Value::Mapping(map) => {
            for (k, v) in map {
                if let Some(ks) = k.as_str() {
                    let next_len = if prefix.is_empty() {
                        ks.len()
                    } else {
                        prefix.len().saturating_add(1).saturating_add(ks.len())
                    };
                    if next_len > MAX_LOCALE_KEY_BYTES {
                        return Err(HermesError::Security(format!(
                            "locale YAML key length exceeds maximum of {MAX_LOCALE_KEY_BYTES} bytes"
                        )));
                    }
                    let next = if prefix.is_empty() {
                        ks.to_owned()
                    } else {
                        format!("{prefix}.{ks}")
                    };
                    flatten_yaml(&next, v, depth + 1, out)?;
                }
            }
        }
        serde_yaml_ng::Value::String(s) if !prefix.is_empty() => {
            if !out.contains_key(prefix) && out.len() >= MAX_LOCALE_ENTRIES {
                return Err(HermesError::Security(format!(
                    "locale YAML entry count exceeds maximum of {MAX_LOCALE_ENTRIES}"
                )));
            }
            out.insert(prefix.to_owned(), s.clone());
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn i18n_rejects_oversized_and_symlink_locale_files() {
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let en = home.locales_dir().join("en.yaml");
        let len = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap() + 1;
        std::fs::write(&en, vec![b' '; len]).unwrap();
        assert!(matches!(
            I18nCatalog::load(&home, None, "en"),
            Err(HermesError::Security(_))
        ));
        std::fs::remove_file(&en).unwrap();

        #[cfg(unix)]
        {
            let outside = dir.path().join("outside.yaml");
            std::fs::write(&outside, "greeting: hi\n").unwrap();
            std::os::unix::fs::symlink(&outside, &en).unwrap();
            assert!(matches!(
                I18nCatalog::load(&home, None, "en"),
                Err(HermesError::Security(_))
            ));
        }
    }

    #[test]
    fn i18n_rejects_yaml_aliases_and_allows_quoted_punctuation() {
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let en = home.locales_dir().join("en.yaml");
        for bad in [
            "a: &x \"hi\"\nb: *x\n",
            "base: &b\n  hi: \"hello\"\n<<: *b\n",
            "arr: [&x \"hi\", *x]\n",
            "map: {k: &x \"hi\", v: *x}\n",
            "extra: [a:\"]\nanchor: &x \"1\"\nalias: *x\nz: [b:\"]\n",
            "extra: [a:\"]\n<<: *x\nz: [b:\"]\n",
            "explicit: {?:&x}\n",
        ] {
            std::fs::write(&en, bad).unwrap();
            assert!(
                matches!(
                    I18nCatalog::load(&home, None, "en"),
                    Err(HermesError::Security(_))
                ),
                "expected Security error for locale YAML:\n{bad}"
            );
        }

        let good = "# *not_an_alias &also_not\ngreeting:\n  star: \"a * b\"\n  url: \"https://x?a=1&b=2\"\n  glob: \"*.rs\"\n";
        std::fs::write(&en, good).unwrap();
        let cat = I18nCatalog::load(&home, None, "en").unwrap();
        assert_eq!(cat.translate("greeting.star"), "a * b");
        assert_eq!(cat.translate("greeting.url"), "https://x?a=1&b=2");
        assert_eq!(cat.translate("greeting.glob"), "*.rs");
    }

    #[test]
    fn get_returns_explicit_entry_even_when_value_equals_key() {
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(
            home.locales_dir().join("en.yaml"),
            "tui:\n  same: \"tui.same\"\n",
        )
        .unwrap();

        let cat = I18nCatalog::load(&home, None, "en").unwrap();
        assert_eq!(cat.get("tui.same"), Some("tui.same"));
        assert_eq!(cat.get("tui.missing"), None);
        assert_eq!(cat.translate("tui.same"), "tui.same");
    }

    #[test]
    fn flatten_yaml_enforces_depth_entry_and_key_length_caps() {
        // Depth cap: MAX_LOCALE_DEPTH nested levels succeed; MAX_LOCALE_DEPTH + 1 fails.
        let mut at_limit = serde_yaml_ng::Value::String("ok".to_owned());
        for _ in 0..MAX_LOCALE_DEPTH {
            let mut map = serde_yaml_ng::Mapping::new();
            map.insert(serde_yaml_ng::Value::String("k".to_owned()), at_limit);
            at_limit = serde_yaml_ng::Value::Mapping(map);
        }
        let mut out = BTreeMap::new();
        assert!(flatten_yaml("", &at_limit, 0, &mut out).is_ok());
        assert_eq!(out.len(), 1);

        let mut too_deep_map = serde_yaml_ng::Mapping::new();
        too_deep_map.insert(serde_yaml_ng::Value::String("k".to_owned()), at_limit);
        let too_deep = serde_yaml_ng::Value::Mapping(too_deep_map);
        let mut out = BTreeMap::new();
        assert!(matches!(
            flatten_yaml("", &too_deep, 0, &mut out),
            Err(HermesError::Security(_))
        ));

        // Key-length cap: MAX_LOCALE_KEY_BYTES succeeds; dotted overflow (+1) fails.
        let mut ok_key_map = serde_yaml_ng::Mapping::new();
        ok_key_map.insert(
            serde_yaml_ng::Value::String("k".repeat(MAX_LOCALE_KEY_BYTES)),
            serde_yaml_ng::Value::String("v".to_owned()),
        );
        let mut out = BTreeMap::new();
        assert!(flatten_yaml("", &serde_yaml_ng::Value::Mapping(ok_key_map), 0, &mut out).is_ok());
        assert_eq!(out.len(), 1);

        let half = MAX_LOCALE_KEY_BYTES / 2;
        let mut inner = serde_yaml_ng::Mapping::new();
        inner.insert(
            serde_yaml_ng::Value::String("b".repeat(MAX_LOCALE_KEY_BYTES - half)),
            serde_yaml_ng::Value::String("v".to_owned()),
        );
        let mut outer = serde_yaml_ng::Mapping::new();
        outer.insert(
            serde_yaml_ng::Value::String("a".repeat(half)),
            serde_yaml_ng::Value::Mapping(inner),
        );
        let mut out = BTreeMap::new();
        assert!(matches!(
            flatten_yaml("", &serde_yaml_ng::Value::Mapping(outer), 0, &mut out),
            Err(HermesError::Security(_))
        ));

        // Entry-count cap: MAX_LOCALE_ENTRIES succeeds, overwriting an existing key succeeds,
        // and inserting one additional distinct key fails.
        let mut full_map = serde_yaml_ng::Mapping::new();
        for i in 0..MAX_LOCALE_ENTRIES {
            full_map.insert(
                serde_yaml_ng::Value::String(format!("k{i}")),
                serde_yaml_ng::Value::String("v".to_owned()),
            );
        }
        let mut out = BTreeMap::new();
        assert!(flatten_yaml("", &serde_yaml_ng::Value::Mapping(full_map), 0, &mut out).is_ok());
        assert_eq!(out.len(), MAX_LOCALE_ENTRIES);

        let mut overlay = serde_yaml_ng::Mapping::new();
        overlay.insert(
            serde_yaml_ng::Value::String("k0".to_owned()),
            serde_yaml_ng::Value::String("updated".to_owned()),
        );
        assert!(flatten_yaml("", &serde_yaml_ng::Value::Mapping(overlay), 0, &mut out).is_ok());
        assert_eq!(out.len(), MAX_LOCALE_ENTRIES);
        assert_eq!(out.get("k0").map(String::as_str), Some("updated"));

        let mut extra = serde_yaml_ng::Mapping::new();
        extra.insert(
            serde_yaml_ng::Value::String("overflow".to_owned()),
            serde_yaml_ng::Value::String("nope".to_owned()),
        );
        assert!(matches!(
            flatten_yaml("", &serde_yaml_ng::Value::Mapping(extra), 0, &mut out),
            Err(HermesError::Security(_))
        ));
        assert_eq!(out.len(), MAX_LOCALE_ENTRIES);
    }
}
