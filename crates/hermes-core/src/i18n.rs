//! Layered YAML i18n catalog resolving profile overlays -> bundled locales -> English fallback.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::HermesResult;
use crate::paths::HermesHome;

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
    let val: serde_yaml_ng::Value = serde_yaml_ng::from_str(&raw)?;
    flatten_yaml("", &val, target);
    Ok(())
}

fn flatten_yaml(prefix: &str, value: &serde_yaml_ng::Value, out: &mut BTreeMap<String, String>) {
    match value {
        serde_yaml_ng::Value::Mapping(map) => {
            for (k, v) in map {
                if let Some(ks) = k.as_str() {
                    let next = if prefix.is_empty() {
                        ks.to_owned()
                    } else {
                        format!("{prefix}.{ks}")
                    };
                    flatten_yaml(&next, v, out);
                }
            }
        }
        serde_yaml_ng::Value::String(s) if !prefix.is_empty() => {
            out.insert(prefix.to_owned(), s.clone());
        }
        _ => {}
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::HermesError;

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
}
