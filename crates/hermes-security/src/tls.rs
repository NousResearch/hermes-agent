//! Additive custom certificate authorities for outbound rustls clients.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use reqwest::{Certificate, ClientBuilder};

type CaCertificateCache = HashMap<Vec<String>, Vec<Certificate>>;

const MAX_EXTRA_CA_CACHE_KEYS: usize = 16;
static EXTRA_CA_CACHE: OnceLock<Mutex<CaCertificateCache>> = OnceLock::new();

/// Build a reqwest client with Mozilla WebPKI roots and optional PEM CA bundles.
///
/// Both `SSL_CERT_FILE` and `HERMES_EXTRA_CA_CERT` are additive. Missing files
/// are ignored, while unreadable or malformed bundles produce warnings without
/// disabling certificate verification or the built-in public roots.
pub fn reqwest_client_builder_with_extra_ca() -> ClientBuilder {
    let mut builder = reqwest::Client::builder().tls_built_in_root_certs(true);
    let mut seen = BTreeSet::new();
    let mut paths = Vec::new();
    for key in ["SSL_CERT_FILE", "HERMES_EXTRA_CA_CERT"] {
        let Some(path) = std::env::var(key)
            .ok()
            .map(|path| path.trim().to_owned())
            .filter(|path| !path.is_empty())
        else {
            continue;
        };
        if seen.insert(path.clone()) {
            paths.push(path);
        }
    }
    if paths.is_empty() {
        return builder;
    }
    let cache = EXTRA_CA_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    for certificate in cached_extra_ca_certificates(cache, &paths) {
        builder = builder.add_root_certificate(certificate);
    }
    builder
}

fn lock_ca_cache(cache: &Mutex<CaCertificateCache>) -> MutexGuard<'_, CaCertificateCache> {
    match cache.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            guard.clear();
            cache.clear_poison();
            guard
        }
    }
}

fn cached_extra_ca_certificates(
    cache: &Mutex<CaCertificateCache>,
    paths: &[String],
) -> Vec<Certificate> {
    if let Some(certificates) = lock_ca_cache(cache).get(paths).cloned() {
        return certificates;
    }

    let mut certificates = Vec::new();
    for path in paths {
        certificates.extend(read_extra_ca_certificates(
            "SSL_CERT_FILE/HERMES_EXTRA_CA_CERT",
            Path::new(path),
        ));
    }

    let mut cache = lock_ca_cache(cache);
    if let Some(cached) = cache.get(paths) {
        return cached.clone();
    }
    if cache.len() >= MAX_EXTRA_CA_CACHE_KEYS {
        cache.clear();
    }
    cache.insert(paths.to_vec(), certificates.clone());
    certificates
}

const MAX_EXTRA_CA_BUNDLE_BYTES: u64 = 2 * 1024 * 1024;

fn read_extra_ca_certificates(key: &str, path: &Path) -> Vec<Certificate> {
    let mut pem = Vec::new();
    let read_result = std::fs::File::open(path).and_then(|file| {
        let mut reader = std::io::Read::take(file, MAX_EXTRA_CA_BUNDLE_BYTES + 1);
        std::io::Read::read_to_end(&mut reader, &mut pem)
    });
    match read_result {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(%key, "optional CA bundle is absent");
            return Vec::new();
        }
        Err(error) => {
            tracing::warn!(%key, error_kind = ?error.kind(), "cannot read optional CA bundle");
            return Vec::new();
        }
    }
    if pem.len() as u64 > MAX_EXTRA_CA_BUNDLE_BYTES {
        tracing::warn!(%key, max_bytes = MAX_EXTRA_CA_BUNDLE_BYTES, "optional CA bundle exceeds size limit");
        return Vec::new();
    }
    match Certificate::from_pem_bundle(&pem) {
        Ok(certificates) if !certificates.is_empty() => {
            tracing::debug!(%key, count = certificates.len(), "loaded additional CA certificates");
            certificates
        }
        Ok(_) => {
            tracing::warn!(%key, "optional CA bundle contains no PEM certificates");
            Vec::new()
        }
        Err(_) => {
            tracing::warn!(%key, "cannot parse optional CA bundle");
            Vec::new()
        }
    }
}

#[cfg(test)]
fn add_extra_ca_file(mut builder: ClientBuilder, key: &str, path: &Path) -> (ClientBuilder, usize) {
    let certificates = read_extra_ca_certificates(key, path);
    let count = certificates.len();
    for certificate in certificates {
        builder = builder.add_root_certificate(certificate);
    }
    (builder, count)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use rustls::RootCertStore;
    use rustls_pki_types::{CertificateDer, pem::PemObject};

    use super::*;

    const TEST_CA: &str = r"-----BEGIN CERTIFICATE-----
MIIDNTCCAh2gAwIBAgIUTwrT7m6eX1T0n3g0ppOFLC5FRFMwDQYJKoZIhvcNAQEL
BQAwIjEgMB4GA1UEAwwXSGVybWVzIENvbnRyYWN0IFRlc3QgQ0EwHhcNMjYxMjE0
MTMzNjU4WhcNMzYxMjExMTMzNjU4WjAiMSAwHgYDVQQDDBdIZXJtZXMgQ29udHJh
Y3QgVGVzdCBDQTCCASIwDQYJKoZIhvcNAQEBBQADggEPADCCAQoCggEBAM54MV0P
C3gXQ/Dulp5I/hLdxJKZGPQKVHVULr6XHwYoGKUqkJn6gy8ucQ088zh/BgiFIQ+t
Zy8W04OzUoG5nKkXUzULBsbFpvvy3P4VAPYXWqEf6xvzWI4ycfE8bZH5nNFdpUmZ
zCiRP6x14P8noctnPxBxknN0TveFsGNya4se5GS1dK/tfNNMpYFBFG8QGRkgy5Vl
jS9GaGoeUcoIz1gHUG1JJtyNJKgPO8Vgq8lA/ArLmEdpY8/2QR5OrZfC/xqtl5HY
t+8ARZmEkmqjfklA7GgdmIHi42VCx0h4PpkdNNUy1SsGFmrQD1UFWyRG388s9syz
JMI5ZG6BMvVtsR8CAwEAAaNjMGEwHQYDVR0OBBYEFMz98YjWFL3mOp32aHZ07K3S
x9/wMB8GA1UdIwQYMBaAFMz98YjWFL3mOp32aHZ07K3Sx9/wMA8GA1UdEwEB/wQF
MAMBAf8wDgYDVR0PAQH/BAQDAgEGMA0GCSqGSIb3DQEBCwUAA4IBAQALc+YBgDg3
FpOPpNuGKI+RUCDP/3H28hkcq2yuCbg+/YTWijAlCGgoCQR1ZL7rh8h019MADkoD
SpI5B80c5zQ85kgcFPWS5wemii8VtwPe+SA17s14qAyY3Paaen2+yQUoY8NEsj8s
41xtCUT6vzubteiOcN277v3ay0YHPCSIDCoafK62Kx4T4btntMyfYxi53AGeU9KQ
m2oxO+qCXUiHVG2jP4Xv/FHCWzTz0c7rwVURDGu+f8/5L8iV/IjmP7fmlxAF2Jts
CGjSsk8fWb9UmpA8o8Jq8o/qe78mBrp+diMqilX7VJe6xZEsfIQi/BSbOP6hsfO7
/VNzHWlPWBfe
-----END CERTIFICATE-----";

    #[test]
    fn webpki_roots_and_extra_pem_bundle_are_additive() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("extra-ca.pem");
        std::fs::write(&bundle, format!("{TEST_CA}\n{TEST_CA}")).unwrap();
        let (builder, loaded) = add_extra_ca_file(
            reqwest::Client::builder().tls_built_in_root_certs(true),
            "HERMES_EXTRA_CA_CERT",
            &bundle,
        );
        assert_eq!(loaded, 2);
        builder.build().unwrap();

        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let webpki_count = roots.len();
        assert!(webpki_count > 0);
        let custom = CertificateDer::pem_slice_iter(TEST_CA.as_bytes())
            .next()
            .unwrap()
            .unwrap();
        let (added, ignored) = roots.add_parsable_certificates([custom]);
        assert_eq!((added, ignored), (1, 0));
        assert_eq!(roots.len(), webpki_count + 1);
    }

    #[test]
    fn absent_or_invalid_extra_ca_keeps_a_verifying_client() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing-ca.pem");
        let (builder, loaded) = add_extra_ca_file(
            reqwest::Client::builder().tls_built_in_root_certs(true),
            "SSL_CERT_FILE",
            &missing,
        );
        assert_eq!(loaded, 0);
        builder.build().unwrap();

        std::fs::write(&missing, "not a PEM certificate").unwrap();
        let (builder, loaded) = add_extra_ca_file(
            reqwest::Client::builder().tls_built_in_root_certs(true),
            "SSL_CERT_FILE",
            &missing,
        );
        assert_eq!(loaded, 0);
        builder.build().unwrap();
    }

    #[test]
    fn extra_ca_size_limit_and_symlinked_bundle_are_handled() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("bundle.pem");
        let oversized = usize::try_from(MAX_EXTRA_CA_BUNDLE_BYTES).unwrap() + 1;
        std::fs::write(&bundle, vec![b'x'; oversized]).unwrap();
        assert!(read_extra_ca_certificates("HERMES_EXTRA_CA_CERT", &bundle).is_empty());

        #[cfg(unix)]
        {
            std::fs::write(&bundle, TEST_CA).unwrap();
            let projected = directory.path().join("projected-ca.pem");
            std::os::unix::fs::symlink(&bundle, &projected).unwrap();
            assert_eq!(
                read_extra_ca_certificates("HERMES_EXTRA_CA_CERT", &projected).len(),
                1
            );
        }
    }

    #[test]
    fn extra_ca_cache_reuses_keys_and_inserts_different_paths() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("first.pem");
        let second = directory.path().join("second.pem");
        std::fs::write(&first, format!("{TEST_CA}\n{TEST_CA}")).unwrap();
        std::fs::write(&second, TEST_CA).unwrap();
        let cache = Mutex::new(HashMap::new());
        let first_paths = vec![first.to_string_lossy().into_owned()];
        let second_paths = vec![second.to_string_lossy().into_owned()];

        assert_eq!(cached_extra_ca_certificates(&cache, &first_paths).len(), 2);
        std::fs::write(&first, "not a PEM certificate").unwrap();
        assert_eq!(cached_extra_ca_certificates(&cache, &first_paths).len(), 2);
        assert_eq!(cached_extra_ca_certificates(&cache, &second_paths).len(), 1);
        assert_eq!(cache.lock().unwrap().len(), 2);

        for idx in 0..MAX_EXTRA_CA_CACHE_KEYS {
            let key = vec![
                directory
                    .path()
                    .join(format!("extra-{idx}.pem"))
                    .to_string_lossy()
                    .into_owned(),
            ];
            let _ = cached_extra_ca_certificates(&cache, &key);
        }
        assert!(cache.lock().unwrap().len() <= MAX_EXTRA_CA_CACHE_KEYS);

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = cache.lock().unwrap();
            panic!("poison cache");
        }));
        assert_eq!(cached_extra_ca_certificates(&cache, &second_paths).len(), 1);
        assert_eq!(cache.lock().unwrap().len(), 1);
    }
}
