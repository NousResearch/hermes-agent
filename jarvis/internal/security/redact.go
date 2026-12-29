// Package security holds the content and network defences used across the agent: secret redaction,
// untrusted content framing, injection scanning and the SSRF guard.
package security

import (
	"regexp"
	"strings"
)

const redacted = "[redacted-secret]"

// secretPatterns match credentials by their own shape, so they can be replaced whole.
var secretPatterns = []*regexp.Regexp{
	regexp.MustCompile(`\bsk-[A-Za-z0-9_-]{20,}`),
	regexp.MustCompile(`\bnvapi-[A-Za-z0-9_-]{20,}`),
	regexp.MustCompile(`\bgh[pousr]_[A-Za-z0-9]{30,}`),
	regexp.MustCompile(`\bgithub_pat_[A-Za-z0-9_]{30,}`),
	regexp.MustCompile(`\bglpat-[A-Za-z0-9_-]{20,}`),
	regexp.MustCompile(`\b(?:AKIA|ASIA)[A-Z0-9]{16}\b`),
	regexp.MustCompile(`\bAIza[A-Za-z0-9_-]{35}`),
	regexp.MustCompile(`\bxox[abeoprs]-[A-Za-z0-9-]{10,}`),
	regexp.MustCompile(`\bhf_[A-Za-z0-9]{30,}`),
	regexp.MustCompile(`\bnpm_[A-Za-z0-9]{30,}`),
	regexp.MustCompile(`\b[rs]k_live_[A-Za-z0-9]{20,}`),
	regexp.MustCompile(`\bjv[ug]_[A-Za-z0-9_-]{40,}`),
	regexp.MustCompile(`\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}`),
	regexp.MustCompile(`(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\z)`),
}

// contextRules match credentials by what surrounds them. Group 1 is the secret.
var contextRules = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\bauthorization["']?\s*[:=]\s*["']?(?:bearer|basic|token)\s+([A-Za-z0-9._~+/=-]{8,})`),
	regexp.MustCompile(`\b[a-z][a-z0-9+.-]*://[^\s:/@]+:([^\s@/]{3,})@`),
	regexp.MustCompile(`(?i)\b[A-Z0-9_-]*(?:api[_-]?key|secret|passwd|password|senha|access[_-]?token|auth[_-]?token|private[_-]?key)["']?\s*[:=]\s*["']?([^\s"',;<>(){}\[\]$]{8,})`),
}

// codeReference matches values that are code reading a secret from somewhere, such as os.environ.
var codeReference = regexp.MustCompile(`^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$`)

// RedactSecrets replaces recognisable credentials. It is a heuristic: it lowers the chance of a leak
// and does not prove that a text is free of secrets.
func RedactSecrets(s string) string {
	if len(s) < 8 {
		return s
	}
	for _, re := range secretPatterns {
		s = re.ReplaceAllString(s, redacted)
	}
	for _, re := range contextRules {
		s = redactGroup(re, s)
	}
	return s
}

func redactGroup(re *regexp.Regexp, s string) string {
	matches := re.FindAllStringSubmatchIndex(s, -1)
	if matches == nil {
		return s
	}
	var b strings.Builder
	last := 0
	for _, m := range matches {
		value := s[m[2]:m[3]]
		if value == redacted || codeReference.MatchString(value) || strings.HasPrefix(s[m[3]:], "(") {
			continue
		}
		b.WriteString(s[last:m[2]])
		b.WriteString(redacted)
		last = m[3]
	}
	b.WriteString(s[last:])
	return b.String()
}

// HasSecret reports whether RedactSecrets would change s.
func HasSecret(s string) bool { return RedactSecrets(s) != s }

// secretFiles are names that usually hold credentials. Tools never read or write them.
var secretFiles = regexp.MustCompile(`(?i)^(?:\.env(?:\..+)?|\.envrc|\.netrc|_netrc|\.pgpass|\.npmrc|\.pypirc|\.git-credentials|credentials|credentials\.json|secrets?\.(?:ya?ml|json|toml)|id_(?:rsa|dsa|ecdsa|ed25519)|.+\.(?:pem|key|p12|pfx|jks|keystore|kdbx))$`)

// publicTemplates are the exceptions: files that exist to be committed.
var publicTemplates = regexp.MustCompile(`(?i)^\.env\.(?:example|sample|template|dist)$`)

// secretDirs hold credentials whatever the file name is.
var secretDirs = map[string]bool{".ssh": true, ".gnupg": true, ".aws": true, ".kube": true, ".docker": true, ".azure": true, ".gcloud": true}

// IsSecretPath reports whether a slash-separated path names a file that usually holds credentials.
func IsSecretPath(path string) bool {
	parts := strings.Split(strings.ReplaceAll(path, `\`, "/"), "/")
	for _, p := range parts {
		if secretDirs[strings.ToLower(p)] {
			return true
		}
	}
	name := parts[len(parts)-1]
	return secretFiles.MatchString(name) && !publicTemplates.MatchString(name)
}
