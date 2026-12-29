package security

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"syscall"
	"time"
)

// ErrBlockedAddress reports a connection to an address the agent must not reach.
var ErrBlockedAddress = errors.New("address is not allowed")

// blockedRanges complements the netip predicates with ranges they do not cover.
var blockedRanges = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"),
	netip.MustParsePrefix("100.64.0.0/10"), // CGNAT, also Tailscale
	netip.MustParsePrefix("192.0.0.0/24"),
	netip.MustParsePrefix("192.0.2.0/24"),
	netip.MustParsePrefix("198.18.0.0/15"),
	netip.MustParsePrefix("198.51.100.0/24"),
	netip.MustParsePrefix("203.0.113.0/24"),
	netip.MustParsePrefix("240.0.0.0/4"),
	netip.MustParsePrefix("64:ff9b::/96"), // NAT64 can embed a private IPv4
	netip.MustParsePrefix("64:ff9b:1::/48"),
	netip.MustParsePrefix("2001::/32"), // Teredo
	netip.MustParsePrefix("2002::/16"), // 6to4
	netip.MustParsePrefix("2001:db8::/32"),
}

// CheckAddr rejects every address that is not public unicast.
func CheckAddr(a netip.Addr) error {
	a = a.Unmap()
	if !a.IsValid() || !a.IsGlobalUnicast() || a.IsPrivate() {
		return fmt.Errorf("%w: %s is not a public address", ErrBlockedAddress, a)
	}
	for _, p := range blockedRanges {
		if p.Contains(a) {
			return fmt.Errorf("%w: %s is in the reserved range %s", ErrBlockedAddress, a, p)
		}
	}
	return nil
}

// PublicDialer returns a dialer that checks the resolved address of every connection right before it
// is made. Checking there, and not on the URL, also covers DNS rebinding and redirects.
func PublicDialer(timeout time.Duration) *net.Dialer {
	return &net.Dialer{
		Timeout: timeout,
		ControlContext: func(_ context.Context, _, address string, _ syscall.RawConn) error {
			ap, err := netip.ParseAddrPort(address)
			if err != nil {
				return fmt.Errorf("%w: %s", ErrBlockedAddress, address)
			}
			return CheckAddr(ap.Addr())
		},
	}
}

// CheckURL rejects URLs that can never be fetched, before any connection.
func CheckURL(raw string) (*url.URL, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("invalid URL: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return nil, fmt.Errorf("%w: scheme %q, only http and https", ErrBlockedAddress, u.Scheme)
	}
	if u.User != nil {
		return nil, fmt.Errorf("%w: credentials in the URL", ErrBlockedAddress)
	}
	if u.Hostname() == "" {
		return nil, errors.New("URL has no host")
	}
	if a, err := netip.ParseAddr(u.Hostname()); err == nil {
		if err := CheckAddr(a); err != nil {
			return nil, err
		}
	}
	return u, nil
}

// PublicTransport is an http.Transport that only reaches public addresses. It ignores proxy
// variables on purpose: through a proxy the dialer would check the proxy, not the destination.
func PublicTransport(dialTimeout time.Duration) *http.Transport {
	return &http.Transport{
		Proxy:                 nil,
		DialContext:           PublicDialer(dialTimeout).DialContext,
		ForceAttemptHTTP2:     true,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 30 * time.Second,
		IdleConnTimeout:       30 * time.Second,
		MaxIdleConns:          16,
	}
}
