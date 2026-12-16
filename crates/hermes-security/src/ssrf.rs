//! Server-side request forgery (SSRF) protections.
//!
//! [`SsrfPolicy::validate_url`] only approves `http`/`https` URLs without embedded
//! credentials whose destination host has valid syntax and is a public, non-sensitive
//! address. IDNA-normalized domain names must contain dot-separated `[a-z0-9_-]`
//! labels of 1–63 bytes, with at most 253 bytes in total and one optional trailing
//! dot. Loopback, private, link-local, CGNAT, multicast, documentation, benchmarking,
//! and reserved ranges (for both IPv4 and IPv6) plus cloud metadata endpoints are
//! refused unless the caller explicitly opts into private-address targeting with
//! `allow_private`. Host syntax is enforced even with that opt-in, so malformed names
//! cannot bypass validation. `http://localhost./` is refused just like
//! `http://localhost/`.
//!
//! [`SsrfPolicy::validate_url`] inspects only the *literal* host of the URL. For
//! DNS rebinding protection, pair it with [`SsrfPolicy::resolve_and_validate_url`],
//! which resolves the host and validates every concrete address against
//! [`SsrfPolicy::validate_ip`]; an HTTP client should then pin the connection to the
//! returned addresses.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use hermes_core::HermesResult;
use url::{Host, Url};

use crate::SecurityViolation;

/// Blocked IPv4 networks as `(network, prefix length, reason)` tuples.
const IPV4_BLOCKS: &[(Ipv4Addr, u8, &str)] = &[
    (Ipv4Addr::new(127, 0, 0, 0), 8, "IPv4 loopback"),
    (Ipv4Addr::new(10, 0, 0, 0), 8, "IPv4 private"),
    (Ipv4Addr::new(172, 16, 0, 0), 12, "IPv4 private"),
    (Ipv4Addr::new(192, 168, 0, 0), 16, "IPv4 private"),
    (Ipv4Addr::new(100, 64, 0, 0), 10, "IPv4 carrier-grade NAT"),
    (Ipv4Addr::new(169, 254, 0, 0), 16, "IPv4 link-local"),
    (Ipv4Addr::UNSPECIFIED, 8, "IPv4 unspecified"),
    (Ipv4Addr::BROADCAST, 32, "IPv4 broadcast"),
    (Ipv4Addr::new(224, 0, 0, 0), 4, "IPv4 multicast"),
    (Ipv4Addr::new(198, 18, 0, 0), 15, "IPv4 benchmarking"),
    (Ipv4Addr::new(192, 0, 2, 0), 24, "IPv4 documentation"),
    (Ipv4Addr::new(198, 51, 100, 0), 24, "IPv4 documentation"),
    (Ipv4Addr::new(203, 0, 113, 0), 24, "IPv4 documentation"),
    (Ipv4Addr::new(240, 0, 0, 0), 4, "IPv4 reserved"),
];

/// Blocked IPv6 networks as `(network, prefix length, reason)` tuples.
const IPV6_BLOCKS: &[(Ipv6Addr, u8, &str)] = &[
    (Ipv6Addr::LOCALHOST, 128, "IPv6 loopback"),
    (Ipv6Addr::UNSPECIFIED, 128, "IPv6 unspecified"),
    (
        Ipv6Addr::new(0xfc00, 0, 0, 0, 0, 0, 0, 0),
        7,
        "IPv6 unique-local",
    ),
    (
        Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 0),
        10,
        "IPv6 link-local",
    ),
    (
        Ipv6Addr::new(0xff00, 0, 0, 0, 0, 0, 0, 0),
        8,
        "IPv6 multicast",
    ),
    (
        Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0),
        32,
        "IPv6 Teredo",
    ),
    (Ipv6Addr::new(0x2002, 0, 0, 0, 0, 0, 0, 0), 16, "IPv6 6to4"),
    (
        Ipv6Addr::new(0x2001, 0x0002, 0, 0, 0, 0, 0, 0),
        48,
        "IPv6 benchmarking",
    ),
    (
        Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 0),
        32,
        "IPv6 documentation",
    ),
    (
        Ipv6Addr::new(0x3fff, 0, 0, 0, 0, 0, 0, 0),
        20,
        "IPv6 documentation",
    ),
    // NAT64 well-known prefix: the embedded IPv4 address is attacker-influenceable.
    (
        Ipv6Addr::new(0x0064, 0xff9b, 0, 0, 0, 0, 0, 0),
        96,
        "IPv6 NAT64",
    ),
    // NAT64 local-use prefix (locally administered translations).
    (
        Ipv6Addr::new(0x0064, 0xff9b, 0x0001, 0, 0, 0, 0, 0),
        48,
        "IPv6 NAT64 local-use",
    ),
    // IPv4-translated addresses (distinct from IPv4-mapped, handled recursively).
    (
        Ipv6Addr::new(0, 0, 0, 0, 0xffff, 0, 0, 0),
        96,
        "IPv4-translated",
    ),
    // Deprecated site-local scope.
    (
        Ipv6Addr::new(0xfec0, 0, 0, 0, 0, 0, 0, 0),
        10,
        "IPv6 site-local",
    ),
    // Discard-only range.
    (
        Ipv6Addr::new(0x0100, 0, 0, 0, 0, 0, 0, 0),
        64,
        "IPv6 discard-only",
    ),
];

/// Hostnames and hostname suffixes that are refused even before DNS resolution.
const BLOCKED_HOST_SUFFIXES: &[&str] = &[
    "localhost",
    ".localhost",
    ".local",
    ".internal",
    "metadata.google.internal",
    "169.254.169.254",
];

/// SSRF guard for outbound `http`/`https` requests.
///
/// The type is a stateless namespace: every operation is an associated function.
#[derive(Debug, Clone, Copy)]
pub struct SsrfPolicy;

impl SsrfPolicy {
    /// Validate a raw URL for outbound fetching and return the parsed [`Url`].
    ///
    /// Fails closed unless the URL uses the `http` or `https` scheme, carries no
    /// embedded username or password, and has a non-empty host. Unless `allow_private`
    /// is set, the host must also resolve to a public, non-sensitive address
    /// (see [`SsrfPolicy::validate_ip`]).
    pub fn validate_url(raw: &str, allow_private: bool) -> HermesResult<Url> {
        let url = Url::parse(raw).map_err(|err| {
            SecurityViolation::Ssrf(format!(
                "cannot parse URL '{}': {err}",
                sanitize_url_for_error(raw)
            ))
        })?;

        let scheme = url.scheme();
        if scheme != "http" && scheme != "https" {
            return Err(SecurityViolation::Ssrf(format!(
                "scheme '{scheme}' is not allowed (only http and https)"
            ))
            .into());
        }

        if !url.username().is_empty() || url.password().is_some() {
            return Err(SecurityViolation::Ssrf(
                "URL must not embed username or password credentials".to_owned(),
            )
            .into());
        }

        let host = url.host().ok_or_else(|| {
            SecurityViolation::Ssrf(format!(
                "URL '{}' has no host component",
                sanitize_url_origin(&url)
            ))
        })?;

        if let Some(reason) = Self::rejection_for_host_syntax(raw, &host) {
            let safe_url = sanitize_url_origin(&url);
            tracing::warn!(url = %safe_url, %reason, "URL rejected by SSRF policy");
            return Err(SecurityViolation::Ssrf(reason).into());
        }

        if allow_private {
            return Ok(url);
        }

        let rejection = match host {
            Host::Ipv4(addr) => Self::rejection_for_ip(IpAddr::V4(addr)),
            Host::Ipv6(addr) => Self::rejection_for_ip(IpAddr::V6(addr)),
            Host::Domain(domain) => {
                // Fully-qualified names carry one optional trailing dot (`localhost.`).
                let lowercase = domain
                    .strip_suffix('.')
                    .unwrap_or(domain)
                    .to_ascii_lowercase();
                BLOCKED_HOST_SUFFIXES
                    .iter()
                    .find(|suffix| lowercase == **suffix || lowercase.ends_with(&**suffix))
                    .map(|suffix| format!("hostname '{domain}' matches blocked suffix '{suffix}'"))
            }
        };
        match rejection {
            Some(reason) => {
                let safe_url = sanitize_url_origin(&url);
                tracing::warn!(url = %safe_url, %reason, "URL rejected by SSRF policy");
                Err(SecurityViolation::Ssrf(reason).into())
            }
            None => Ok(url),
        }
    }

    fn rejection_for_host_syntax(raw: &str, host: &Host<&str>) -> Option<String> {
        let Some((raw_scheme, remainder)) = raw.split_once("://") else {
            return Some("URL authority must be introduced by '//'".to_owned());
        };
        if !raw_scheme.eq_ignore_ascii_case("http") && !raw_scheme.eq_ignore_ascii_case("https") {
            return Some("URL authority must be introduced by '//'".to_owned());
        }
        let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
        let authority = &remainder[..authority_end];
        if authority.is_empty() {
            return Some("URL has no host component".to_owned());
        }
        if authority.contains('@') {
            return Some("URL must not embed username or password credentials".to_owned());
        }
        if authority
            .chars()
            .any(|ch| ch == '\\' || ch == '%' || ch.is_control() || ch.is_whitespace())
        {
            return Some(
                "URL authority must not contain backslashes, percent-escapes, controls, or whitespace"
                    .to_owned(),
            );
        }

        let Host::Domain(domain) = host else {
            return None;
        };
        let domain = domain.strip_suffix('.').unwrap_or(domain);
        if domain.is_empty() || domain.len() > 253 {
            return Some(format!("hostname '{domain}' has an invalid length"));
        }
        if domain.split('.').any(|label| {
            label.is_empty()
                || label.len() > 63
                || !label.bytes().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'-' | b'_')
                })
        }) {
            return Some(format!(
                "hostname '{domain}' must contain only 1-63 byte labels of [a-z0-9_-]"
            ));
        }
        None
    }

    /// Validate a literal IP address for outbound connections.
    ///
    /// Blocks loopback, private, link-local, CGNAT, unspecified, broadcast, multicast,
    /// benchmarking, documentation, and reserved ranges for IPv4; and loopback,
    /// unspecified, unique-local, link-local, multicast, IPv4-mapped (recursively
    /// checked as IPv4), IPv4-translated, NAT64 (well-known and local-use), Teredo,
    /// 6to4, benchmarking, site-local, discard-only, and documentation ranges for
    /// IPv6.
    pub fn validate_ip(ip: IpAddr) -> HermesResult<()> {
        if let Some(reason) = Self::rejection_for_ip(ip) {
            tracing::warn!(%ip, %reason, "address rejected by SSRF policy");
            return Err(SecurityViolation::Ssrf(format!("address {ip} is a {reason}")).into());
        }
        Ok(())
    }

    /// Validate `raw_url` and resolve its host, checking every resolved address.
    ///
    /// Combines [`SsrfPolicy::validate_url`] with actual host resolution
    /// (`std::net::ToSocketAddrs`): the URL is parsed and checked as usual, the host
    /// is resolved to concrete [`std::net::SocketAddr`]s, and — unless `allow_private`
    /// is set — every resolved address is passed through [`SsrfPolicy::validate_ip`].
    /// This closes the DNS rebinding window between "URL looks public" and "connection
    /// goes somewhere else": a host that resolves to no address, or to any non-public
    /// address, is rejected with [`hermes_core::HermesError::Security`].
    pub fn resolve_and_validate_url(
        raw_url: &str,
        allow_private: bool,
    ) -> HermesResult<(Url, Vec<std::net::SocketAddr>)> {
        use std::net::ToSocketAddrs;

        let url = Self::validate_url(raw_url, allow_private)?;
        let port = url.port_or_known_default().ok_or_else(|| {
            SecurityViolation::Ssrf(format!(
                "URL '{}' has no usable default port",
                sanitize_url_origin(&url)
            ))
        })?;
        let addrs: Vec<std::net::SocketAddr> = match url.host() {
            Some(Host::Ipv4(ip)) => vec![std::net::SocketAddr::new(IpAddr::V4(ip), port)],
            Some(Host::Ipv6(ip)) => vec![std::net::SocketAddr::new(IpAddr::V6(ip), port)],
            Some(Host::Domain(domain)) => (domain, port)
                .to_socket_addrs()
                .map_err(|err| {
                    SecurityViolation::Ssrf(format!("cannot resolve host '{domain}': {err}"))
                })?
                .collect(),
            None => {
                return Err(SecurityViolation::Ssrf(format!(
                    "URL '{}' has no host component",
                    sanitize_url_origin(&url)
                ))
                .into());
            }
        };
        if addrs.is_empty() {
            return Err(SecurityViolation::Ssrf(format!(
                "URL '{}' resolved to no addresses",
                sanitize_url_origin(&url)
            ))
            .into());
        }
        if !allow_private {
            for addr in &addrs {
                Self::validate_ip(addr.ip())?;
            }
        }
        Ok((url, addrs))
    }

    /// Human-readable rejection reason when `ip` is not safely reachable.
    fn rejection_for_ip(ip: IpAddr) -> Option<String> {
        match ip {
            IpAddr::V4(addr) => Self::rejection_for_ipv4(addr),
            IpAddr::V6(addr) => Self::rejection_for_ipv6(addr),
        }
    }

    fn rejection_for_ipv4(addr: Ipv4Addr) -> Option<String> {
        let bits = u32::from(addr);
        IPV4_BLOCKS
            .iter()
            .find(|(network, prefix, _)| in_cidr4(bits, u32::from(*network), *prefix))
            .map(|(_, _, reason)| (*reason).to_owned())
    }

    fn rejection_for_ipv6(addr: Ipv6Addr) -> Option<String> {
        let bits = u128::from(addr);
        if let Some((_, _, reason)) = IPV6_BLOCKS
            .iter()
            .find(|(network, prefix, _)| in_cidr6(bits, u128::from(*network), *prefix))
        {
            return Some((*reason).to_owned());
        }
        // IPv4-mapped (::ffff:0:0/96) and deprecated IPv4-compatible (::a.b.c.d)
        // addresses are recursively checked as their embedded IPv4 address.
        let embedded = embedded_ipv4(addr);
        if let Some(v4) = embedded
            && let Some(reason) = Self::rejection_for_ipv4(v4)
        {
            return Some(format!("IPv4-mapped {reason}"));
        }
        None
    }
}

/// Extract the IPv4 address embedded in an IPv4-mapped or IPv4-compatible address.
fn embedded_ipv4(addr: Ipv6Addr) -> Option<Ipv4Addr> {
    let segments = addr.segments();
    if segments[..5] != [0, 0, 0, 0, 0] {
        return None;
    }
    let mapped = segments[5] == 0xffff;
    let compatible = segments[5] == 0 && (segments[6] != 0 || segments[7] != 0);
    if !mapped && !compatible {
        return None;
    }
    let bits = (u32::from(segments[6]) << 16) | u32::from(segments[7]);
    Some(Ipv4Addr::from(bits))
}

/// Check `bits` against a CIDRv4 network.
fn in_cidr4(bits: u32, network: u32, prefix: u8) -> bool {
    if prefix == 0 {
        return true;
    }
    let shift = 32 - u32::from(prefix);
    let mask = u32::MAX << shift;
    (bits & mask) == (network & mask)
}

/// Check `bits` against a CIDRv6 network.
fn in_cidr6(bits: u128, network: u128, prefix: u8) -> bool {
    if prefix == 0 {
        return true;
    }
    let shift = 128 - u32::from(prefix);
    let mask = u128::MAX << shift;
    (bits & mask) == (network & mask)
}

/// Format a parsed [`Url`] as `scheme://host[:port]` without userinfo, path,
/// query, or fragment.
///
/// Opaque (`cannot_be_a_base`), `file`, and hostless URLs are rendered as
/// `<scheme>:<redacted>` so paths and inline payloads are never exposed in
/// logs or error messages.
#[must_use]
pub fn sanitize_url_origin(url: &Url) -> String {
    if url.cannot_be_a_base() || url.scheme() == "file" {
        return format!("{}:<redacted>", url.scheme());
    }
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return format!("{}:<redacted>", url.scheme());
    };
    match url.port() {
        Some(port) => format!("{}://{host}:{port}", url.scheme()),
        None => format!("{}://{host}", url.scheme()),
    }
}

/// Sanitize a raw URL string for safe inclusion in error messages and logs.
///
/// Valid URLs with a host are reduced to `scheme://host[:port]` (omitting
/// userinfo, path, query, and fragment); opaque, `file`, or hostless URLs are
/// reduced to `<scheme>:<redacted>`; unparseable inputs return `"<invalid url>"`.
#[must_use]
pub fn sanitize_url_for_error(raw: &str) -> String {
    Url::parse(raw).map_or_else(
        |_| "<invalid url>".to_owned(),
        |url| sanitize_url_origin(&url),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{SsrfPolicy, sanitize_url_for_error};

    #[test]
    fn sanitize_url_for_error_strips_credentials_path_query_and_fragment() {
        assert_eq!(
            sanitize_url_for_error("https://user:pass@127.0.0.1:8443/v1/search?apikey=secret#frag"),
            "https://127.0.0.1:8443"
        );
        assert_eq!(
            sanitize_url_for_error(
                "https://alice:s3cr3t@169.254.169.254/latest/meta-data?token=tok123#frag456"
            ),
            "https://169.254.169.254"
        );
        assert_eq!(
            sanitize_url_for_error("https://[::1]:8080/secret?x=1"),
            "https://[::1]:8080"
        );
        assert_eq!(
            sanitize_url_for_error("http://[::1]:8080/api?token=abc"),
            "http://[::1]:8080"
        );
        assert_eq!(
            sanitize_url_for_error("not a url?apikey=secret"),
            "<invalid url>"
        );
        assert_eq!(
            sanitize_url_for_error("https://alice:s3cr3t@bad host/?k=v"),
            "<invalid url>"
        );
        assert_eq!(
            sanitize_url_for_error("mailto:user@example.com?s=1"),
            "mailto:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("file:///etc/shadow"),
            "file:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("file://share.example/etc/shadow"),
            "file:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("javascript:alert(1)"),
            "javascript:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("data:text/plain;base64,SECRET"),
            "data:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("foo://user:s3cr3t@/secret"),
            "<invalid url>"
        );
        assert_eq!(sanitize_url_for_error("foo:///secret"), "foo:<redacted>");
    }

    #[test]
    fn ssrf_errors_omit_credentials_paths_queries_and_fragments() {
        let metadata_err = SsrfPolicy::validate_url(
            "https://alice:s3cr3t@169.254.169.254/latest/meta-data?token=tok123#frag456",
            false,
        )
        .unwrap_err()
        .to_string();
        for secret in ["alice", "s3cr3t", "meta-data", "tok123", "frag456"] {
            assert!(!metadata_err.contains(secret), "{metadata_err}");
        }

        let blocked_ip_err = SsrfPolicy::validate_url(
            "https://169.254.169.254/latest/meta-data?token=tok123#frag456",
            false,
        )
        .unwrap_err()
        .to_string();
        for secret in ["meta-data", "tok123", "frag456"] {
            assert!(!blocked_ip_err.contains(secret), "{blocked_ip_err}");
        }

        let invalid_err = SsrfPolicy::validate_url("https://alice:s3cr3t@bad host/?k=v", false)
            .unwrap_err()
            .to_string();
        assert!(invalid_err.contains("<invalid url>"), "{invalid_err}");
        for secret in ["alice", "s3cr3t", "k=v"] {
            assert!(!invalid_err.contains(secret), "{invalid_err}");
        }

        let file_err = SsrfPolicy::validate_url("file:///etc/shadow", false)
            .unwrap_err()
            .to_string();
        assert!(!file_err.contains("/etc/shadow"), "{file_err}");
        assert!(!file_err.contains("shadow"), "{file_err}");

        let js_err = SsrfPolicy::validate_url("javascript:alert(1)", false)
            .unwrap_err()
            .to_string();
        assert!(!js_err.contains("alert"), "{js_err}");
    }
}
