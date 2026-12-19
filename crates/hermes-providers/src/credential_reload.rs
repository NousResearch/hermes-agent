//! Live credential sources used for one bounded retry after HTTP 401.

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{
    FILE_BACKED_ENV_KEYS, HermesError, HermesResult, ScopeBoundSecretStore, SecretStore,
    read_file_backed_secret,
};
use hermes_security::Redactor;
use tokio::sync::watch;
use tokio::time::sleep;
use zeroize::Zeroizing;

use crate::types::ProviderError;

/// Asynchronous source of the current credential for one provider profile.
///
/// The interface deliberately carries only a secret and cannot change the
/// provider's validated HTTP route.
#[async_trait]
pub trait CredentialReload: fmt::Debug + Send + Sync {
    /// Read the latest value from the backing source.
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>>;
}

/// Live reload from a configured `<KEY>_FILE` mount.
#[derive(Clone)]
pub struct FileCredentialReload {
    path: PathBuf,
    key: String,
}

impl fmt::Debug for FileCredentialReload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileCredentialReload")
            .field("path", &self.path)
            .field("key", &self.key)
            .finish()
    }
}

impl FileCredentialReload {
    /// Configure a reload source without reading it until an HTTP 401 occurs.
    pub fn new(path: impl Into<PathBuf>, key: impl Into<String>) -> HermesResult<Self> {
        let path = path.into();
        let key = key.into();
        if path.as_os_str().is_empty() {
            return Err(HermesError::Validation(format!(
                "{key}_FILE must name a nonempty path"
            )));
        }
        if !FILE_BACKED_ENV_KEYS.contains(&key.as_str()) {
            return Err(HermesError::Validation(format!(
                "{key} is not registered for file-backed secrets"
            )));
        }
        Ok(Self { path, key })
    }

    /// Resolve `<KEY>_FILE` from the trusted launching process environment.
    pub fn from_env(key: &str) -> HermesResult<Option<Self>> {
        Self::from_env_lookup(key, |env_key| std::env::var_os(env_key))
    }

    pub(crate) fn from_env_lookup<F>(key: &str, lookup: F) -> HermesResult<Option<Self>>
    where
        F: Fn(&str) -> Option<OsString>,
    {
        let file_key = format!("{key}_FILE");
        let Some(path) = lookup(&file_key) else {
            return Ok(None);
        };
        Self::new(PathBuf::from(path), key).map(Some)
    }
}

#[async_trait]
impl CredentialReload for FileCredentialReload {
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
        let path = self.path.clone();
        let key = self.key.clone();
        tokio::task::spawn_blocking(move || read_file_backed_secret(&path, &key))
            .await
            .map_err(|error| {
                HermesError::Provider(format!("credential reload worker failed: {error}"))
            })?
            .map(Some)
    }
}

/// Live reload through a store permanently bound to one secret scope.
#[derive(Debug, Clone)]
pub struct SecretStoreCredentialReload {
    store: ScopeBoundSecretStore,
    key: String,
}

impl SecretStoreCredentialReload {
    /// Configure `key` lookup in the supplied fixed scope.
    pub fn new(store: ScopeBoundSecretStore, key: impl Into<String>) -> Self {
        Self {
            store,
            key: key.into(),
        }
    }
}

#[async_trait]
impl CredentialReload for SecretStoreCredentialReload {
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
        let store = self.store.clone();
        let key = self.key.clone();
        tokio::task::spawn_blocking(move || store.get(&key))
            .await
            .map_err(|error| {
                HermesError::Provider(format!("credential reload worker failed: {error}"))
            })?
    }
}

pub(crate) fn ensure_not_cancelled(
    cancel: Option<&watch::Receiver<bool>>,
) -> Result<(), ProviderError> {
    if cancel.is_some_and(|receiver| *receiver.borrow()) {
        Err(ProviderError::Cancelled(
            "provider turn cancelled before credential retry".to_owned(),
        ))
    } else {
        Ok(())
    }
}

pub(crate) async fn sleep_or_cancel(
    delay: Duration,
    cancel: Option<&watch::Receiver<bool>>,
) -> Result<(), ProviderError> {
    ensure_not_cancelled(cancel)?;
    let Some(cancel) = cancel else {
        sleep(delay).await;
        return Ok(());
    };
    let mut rx = cancel.clone();
    tokio::select! {
        biased;
        Ok(_) = rx.wait_for(|cancelled| *cancelled) => Err(ProviderError::Cancelled(
            "provider retry cancelled during backoff".to_owned(),
        )),
        () = sleep(delay) => ensure_not_cancelled(Some(cancel)),
    }
}

pub(crate) async fn reload_rotated_credential(
    reload: Option<&Arc<dyn CredentialReload>>,
    rejected: Option<&Zeroizing<String>>,
    cancel: Option<&watch::Receiver<bool>>,
) -> Result<Option<Zeroizing<String>>, ProviderError> {
    ensure_not_cancelled(cancel)?;
    let (Some(reload), Some(rejected)) = (reload, rejected) else {
        return Ok(None);
    };
    let reload_result = if let Some(cancel) = cancel {
        let mut rx = cancel.clone();
        tokio::select! {
            biased;
            Ok(_) = rx.wait_for(|cancelled| *cancelled) => {
                return Err(ProviderError::Cancelled(
                    "provider turn cancelled during credential reload".to_owned(),
                ));
            }
            result = reload.reload() => result,
        }
    } else {
        reload.reload().await
    };
    let Ok(fresh) = reload_result else {
        tracing::warn!(
            "live credential reload failed after HTTP 401; preserving the authentication failure"
        );
        return Ok(None);
    };
    ensure_not_cancelled(cancel)?;
    Ok(fresh.filter(|value| {
        !value.is_empty() && !Redactor::constant_time_eq(value.as_bytes(), rejected.as_bytes())
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct StaticReload;

    #[async_trait]
    impl CredentialReload for StaticReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(Some(Zeroizing::new("rotated-test-credential".to_owned())))
        }
    }

    #[tokio::test]
    async fn dropped_false_cancel_sender_does_not_cancel_credential_reload() {
        let (cancel_tx, cancel_rx) = watch::channel(false);
        drop(cancel_tx);
        let reload: Arc<dyn CredentialReload> = Arc::new(StaticReload);
        let rejected = Zeroizing::new("rejected-test-credential".to_owned());

        let fresh = reload_rotated_credential(Some(&reload), Some(&rejected), Some(&cancel_rx))
            .await
            .unwrap()
            .unwrap();

        assert_eq!(fresh.as_str(), "rotated-test-credential");
    }

    #[tokio::test]
    async fn dropped_false_cancel_sender_does_not_cancel_retry_backoff() {
        let (cancel_tx, cancel_rx) = watch::channel(false);
        drop(cancel_tx);

        tokio::time::timeout(
            Duration::from_secs(1),
            sleep_or_cancel(Duration::ZERO, Some(&cancel_rx)),
        )
        .await
        .unwrap()
        .unwrap();
    }
}
