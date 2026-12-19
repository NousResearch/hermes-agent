//! Exclusive selection of scope-isolating secret-store providers.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use hermes_core::{
    HermesError, HermesResult, LocalSecretStoreProvider, ScopeBoundSecretStore, SecretStoreProvider,
};

use crate::support::validate_slug;

/// Registry that selects exactly one named secret-store provider.
///
/// The built-in `local` provider is reserved. Duplicate registrations,
/// unavailable providers, failed isolation checks, and unknown names are errors;
/// none silently falls back to local profile files.
#[derive(Clone)]
pub struct ExclusiveSecretStoreLoader {
    providers: BTreeMap<String, Arc<dyn SecretStoreProvider>>,
}

impl fmt::Debug for ExclusiveSecretStoreLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExclusiveSecretStoreLoader")
            .field("providers", &self.providers.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Default for ExclusiveSecretStoreLoader {
    fn default() -> Self {
        Self::with_local()
    }
}

impl ExclusiveSecretStoreLoader {
    /// Build a registry and fail closed if any provider name is ambiguous.
    pub fn new(
        providers: impl IntoIterator<Item = Arc<dyn SecretStoreProvider>>,
    ) -> HermesResult<Self> {
        let mut loader = Self::with_local();
        for provider in providers {
            loader.register(provider)?;
        }
        Ok(loader)
    }

    fn with_local() -> Self {
        let local: Arc<dyn SecretStoreProvider> = Arc::new(LocalSecretStoreProvider);
        Self {
            providers: BTreeMap::from([("local".to_owned(), local)]),
        }
    }

    /// Register one provider, refusing duplicate names including `local`.
    pub fn register(&mut self, provider: Arc<dyn SecretStoreProvider>) -> HermesResult<()> {
        let name = provider.name().to_owned();
        validate_slug(&name, "secret store provider")?;
        if self.providers.contains_key(&name) {
            return Err(HermesError::Config(format!(
                "ambiguous secret store provider registration: '{name}'"
            )));
        }
        self.providers.insert(name, provider);
        Ok(())
    }

    /// Resolve a provider by name without falling back on errors.
    pub fn resolve(&self, name: &str) -> HermesResult<Arc<dyn SecretStoreProvider>> {
        let name = if name.is_empty() { "local" } else { name };
        validate_slug(name, "secret store provider")?;
        let provider = self.providers.get(name).cloned().ok_or_else(|| {
            HermesError::NotFound(format!("secret store provider '{name}' is not registered"))
        })?;
        if !provider.is_available() {
            return Err(HermesError::Config(format!(
                "secret store provider '{name}' is not available"
            )));
        }
        provider.assert_isolating()?;
        Ok(provider)
    }

    /// Resolve exactly one provider and open its store for `profile_home`.
    pub fn open(&self, name: &str, profile_home: &Path) -> HermesResult<ScopeBoundSecretStore> {
        self.resolve(name)?.open(profile_home)
    }

    /// Sorted registered provider names, including the built-in local provider.
    pub fn provider_names(&self) -> Vec<String> {
        self.providers.keys().cloned().collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{LocalSecretStore, SecretLevel, SecretStore};
    use zeroize::Zeroizing;

    use super::*;

    struct TestProvider {
        name: &'static str,
        available: bool,
        isolating: bool,
    }

    impl TestProvider {
        fn named(name: &'static str) -> Arc<dyn SecretStoreProvider> {
            Arc::new(Self {
                name,
                available: true,
                isolating: true,
            })
        }
    }

    impl SecretStoreProvider for TestProvider {
        fn name(&self) -> &str {
            self.name
        }

        fn is_available(&self) -> bool {
            self.available
        }

        fn assert_isolating(&self) -> HermesResult<()> {
            if self.isolating {
                Ok(())
            } else {
                Err(HermesError::Security(
                    "provider failed its isolation check".to_owned(),
                ))
            }
        }

        fn open(&self, _profile_home: &Path) -> HermesResult<ScopeBoundSecretStore> {
            Ok(LocalSecretStore::in_memory().bind())
        }
    }

    #[test]
    fn duplicate_and_reserved_providers_fail_closed() {
        let error = ExclusiveSecretStoreLoader::new(vec![
            TestProvider::named("duplicate"),
            TestProvider::named("duplicate"),
        ])
        .unwrap_err();
        assert!(error.to_string().contains("ambiguous"));

        let mut loader = ExclusiveSecretStoreLoader::default();
        assert!(loader.register(TestProvider::named("local")).is_err());
        assert_eq!(loader.provider_names(), vec!["local"]);
    }

    #[test]
    fn selection_is_exclusive_and_never_falls_back_to_local() {
        let loader =
            ExclusiveSecretStoreLoader::new(vec![TestProvider::named("selected")]).unwrap();
        assert_eq!(loader.resolve("").unwrap().name(), "local");
        assert_eq!(loader.resolve("selected").unwrap().name(), "selected");
        for invalid in ["missing", "../local", "/tmp/local"] {
            assert!(loader.resolve(invalid).is_err(), "resolved {invalid}");
        }

        let directory = tempfile::tempdir().unwrap();
        let store = loader.open("selected", directory.path()).unwrap();
        store
            .set(
                "PROVIDER_KEY",
                Zeroizing::new("selected-value".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        assert!(!directory.path().join(".env").exists());
        assert_eq!(
            store.get("PROVIDER_KEY").unwrap().unwrap().as_str(),
            "selected-value"
        );
    }

    #[test]
    fn unavailable_and_non_isolating_providers_are_refused() {
        let unavailable: Arc<dyn SecretStoreProvider> = Arc::new(TestProvider {
            name: "unavailable",
            available: false,
            isolating: true,
        });
        let loader = ExclusiveSecretStoreLoader::new(vec![unavailable]).unwrap();
        assert!(loader.resolve("unavailable").is_err());

        let non_isolating: Arc<dyn SecretStoreProvider> = Arc::new(TestProvider {
            name: "non-isolating",
            available: true,
            isolating: false,
        });
        let loader = ExclusiveSecretStoreLoader::new(vec![non_isolating]).unwrap();
        assert!(matches!(
            loader.resolve("non-isolating"),
            Err(HermesError::Security(_))
        ));
    }
}
