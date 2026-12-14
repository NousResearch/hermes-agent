//! Additive custom certificate authorities for outbound rustls clients.

use std::collections::BTreeSet;
use std::path::Path;

use reqwest::{Certificate, ClientBuilder};

/// Build a reqwest client with Mozilla WebPKI roots and optional PEM CA bundles.
///
/// Both `SSL_CERT_FILE` and `HERMES_EXTRA_CA_CERT` are additive. Missing files
/// are ignored, while unreadable or malformed bundles produce warnings without
/// disabling certificate verification or the built-in public roots.
pub fn reqwest_client_builder_with_extra_ca() -> ClientBuilder {
    let mut builder = reqwest::Client::builder().tls_built_in_root_certs(true);
    let mut seen = BTreeSet::new();
    for key in ["SSL_CERT_FILE", "HERMES_EXTRA_CA_CERT"] {
        let Some(path) = std::env::var(key)
            .ok()
            .map(|path| path.trim().to_owned())
            .filter(|path| !path.is_empty())
        else {
            continue;
        };
        if seen.insert(path.clone()) {
            builder = add_extra_ca_file(builder, key, Path::new(&path)).0;
        }
    }
    builder
}

fn add_extra_ca_file(mut builder: ClientBuilder, key: &str, path: &Path) -> (ClientBuilder, usize) {
    let pem = match std::fs::read(path) {
        Ok(pem) => pem,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(%key, path = %path.display(), "optional CA bundle is absent");
            return (builder, 0);
        }
        Err(error) => {
            tracing::warn!(%key, path = %path.display(), %error, "cannot read optional CA bundle");
            return (builder, 0);
        }
    };
    let certificates = match Certificate::from_pem_bundle(&pem) {
        Ok(certificates) if !certificates.is_empty() => certificates,
        Ok(_) => {
            tracing::warn!(%key, path = %path.display(), "optional CA bundle contains no PEM certificates");
            return (builder, 0);
        }
        Err(error) => {
            tracing::warn!(%key, path = %path.display(), %error, "cannot parse optional CA bundle");
            return (builder, 0);
        }
    };
    let count = certificates.len();
    for certificate in certificates {
        builder = builder.add_root_certificate(certificate);
    }
    tracing::debug!(%key, path = %path.display(), count, "loaded additional CA certificates");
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
}
