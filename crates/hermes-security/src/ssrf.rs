//! Server-side request forgery (SSRF) protections.
//!
//! [`SsrfPolicy::validate_url`] only approves `http`/`https` URLs without embedded
//! credentials whose destination host is a public, non-sensitive address: loopback,
//! private, link-local, CGNAT, multicast, documentation, benchmarking, and reserved
//! ranges (for both IPv4 and IPv6) plus cloud metadata endpoints are refused unless
//! the caller explicitly opts into private-address targeting with `allow_private`.
//!
//! The policy inspects only the *literal* host of the URL; DNS rebinding during a
//! later connection attempt must be handled by the HTTP client (e.g. by pinning the
//! resolved address back through [`SsrfPolicy::validate_ip`]).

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
        Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 0),
        32,
        "IPv6 documentation",
    ),
    (
        Ipv6Addr::new(0x3fff, 0, 0, 0, 0, 0, 0, 0),
        20,
        "IPv6 documentation",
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
        let url = Url::parse(raw)
            .map_err(|err| SecurityViolation::Ssrf(format!("cannot parse URL '{raw}': {err}")))?;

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

        let host = url
            .host()
            .ok_or_else(|| SecurityViolation::Ssrf(format!("URL '{raw}' has no host component")))?;

        if allow_private {
            return Ok(url);
        }

        let rejection = match host {
            Host::Ipv4(addr) => Self::rejection_for_ip(IpAddr::V4(addr)),
            Host::Ipv6(addr) => Self::rejection_for_ip(IpAddr::V6(addr)),
            Host::Domain(domain) => {
                let lowercase = domain.to_ascii_lowercase();
                BLOCKED_HOST_SUFFIXES
                    .iter()
                    .find(|suffix| lowercase == **suffix || lowercase.ends_with(&**suffix))
                    .map(|suffix| format!("hostname '{domain}' matches blocked suffix '{suffix}'"))
            }
        };
        match rejection {
            Some(reason) => {
                tracing::warn!(url = raw, %reason, "URL rejected by SSRF policy");
                Err(SecurityViolation::Ssrf(reason).into())
            }
            None => Ok(url),
        }
    }

    /// Validate a literal IP address for outbound connections.
    ///
    /// Blocks loopback, private, link-local, CGNAT, unspecified, broadcast, multicast,
    /// benchmarking, documentation, and reserved ranges for IPv4; and loopback,
    /// unspecified, unique-local, link-local, multicast, IPv4-mapped (recursively
    /// checked as IPv4), IPv4-compatible, Teredo, 6to4, and documentation ranges for
    /// IPv6.
    pub fn validate_ip(ip: IpAddr) -> HermesResult<()> {
        if let Some(reason) = Self::rejection_for_ip(ip) {
            tracing::warn!(%ip, %reason, "address rejected by SSRF policy");
            return Err(SecurityViolation::Ssrf(format!("address {ip} is a {reason}")).into());
        }
        Ok(())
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
