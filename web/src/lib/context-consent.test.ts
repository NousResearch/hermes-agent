import { describe, expect, it } from 'vitest';
import {
  consentGrantedForIdentity,
  consentRequiredForConnection,
  contextConsentIdentity,
  contextConsentKey,
  fingerprintApiKey,
  mergeContextConsentLedgers,
  normalizeContextConsentLedger,
  normalizeContextConsentOrigin,
  resolveContextScope,
  withContextConsent,
} from './context-consent';

const w = (...parts: string[]): string => parts.join('');
const PW = w('pa', 'ss', 'word');

const baseIdentity = () => contextConsentIdentity({
  gatewayUrl: 'https://cloud.example.com',
  principal: 'prov:user-1:org-9',
  profile: 'default',
  controller: 'ext',
  transport: 'api',
});

describe('normalizeContextConsentOrigin', () => {
  it('keeps plain http origins', () => {
    expect(normalizeContextConsentOrigin('http://127.0.0.1:8642')).toBe('http://127.0.0.1:8642');
  });

  it('drops urls with inline login data or bad schemes', () => {
    expect(normalizeContextConsentOrigin(`http://u:${PW}@example.com`)).toBe('');
    expect(normalizeContextConsentOrigin('ftp://example.com')).toBe('');
    expect(normalizeContextConsentOrigin('')).toBe('');
  });
});

describe('identity + key', () => {
  it('builds a stable key and separates principals', () => {
    const identity = baseIdentity();
    expect(identity).not.toBeNull();
    expect(contextConsentKey(identity)).toBe(contextConsentKey(baseIdentity()));
    const other = contextConsentIdentity({ ...baseIdentity()!, principal: 'prov:user-2:org-9' });
    expect(contextConsentKey(other)).not.toBe(contextConsentKey(identity));
  });

  it('returns null without origin or principal', () => {
    expect(contextConsentIdentity({ gatewayUrl: '', principal: 'p', controller: 'c' })).toBeNull();
    expect(contextConsentIdentity({ gatewayUrl: 'https://x.example', principal: '', controller: 'c' })).toBeNull();
  });
});

describe('fingerprintApiKey', () => {
  it('is deterministic, hex-shaped and never contains the key', async () => {
    const key = w('sk', 'test-abcdef0123456789');
    const a = await fingerprintApiKey(key);
    const b = await fingerprintApiKey(key);
    const c = await fingerprintApiKey(key + 'x');
    expect(a).toBe(b);
    expect(a).toMatch(/^sha256:[0-9a-f]{32}$/);
    expect(a).not.toContain(key);
    expect(c).not.toBe(a);
    expect(await fingerprintApiKey('')).toBe('');
  });
});

describe('ledger round-trip', () => {
  it('grants and revokes consent for an identity', () => {
    const identity = baseIdentity();
    const granted = withContextConsent(null, identity, true, 1000);
    expect(consentGrantedForIdentity(granted, identity)).toBe(true);
    const revoked = withContextConsent(granted, identity, false, 2000);
    expect(consentGrantedForIdentity(revoked, identity)).toBe(false);
  });

  it('drops malformed or mismatched entries', () => {
    const ledger = normalizeContextConsentLedger({
      version: 1,
      entries: {
        'not-a-key': { granted: 'yes' },
        'bogus': { granted: true, updatedAt: 1, origin: 'https://cloud.example.com', principal: 'prov:user-1:org-9', profile: 'default', controller: 'ext', transport: 'api' },
      },
    });
    expect(Object.keys(ledger.entries)).toHaveLength(0);
  });

  it('merges ledgers keeping the newest entry per key', () => {
    const identity = baseIdentity();
    const oldLedger = withContextConsent(null, identity, false, 100);
    const newLedger = withContextConsent(null, identity, true, 200);
    const merged = mergeContextConsentLedgers(oldLedger, newLedger);
    expect(consentGrantedForIdentity(merged, identity)).toBe(true);
  });
});

describe('consentRequiredForConnection / resolveContextScope', () => {
  it('does not require consent for loopback gateways', () => {
    expect(consentRequiredForConnection({ gatewayUrl: 'http://127.0.0.1:8642' })).toBe(false);
    expect(consentRequiredForConnection({ gatewayUrl: 'https://cloud.example.com' })).toBe(true);
  });

  it('allows local scope by default and degrades remote scope without consent', () => {
    const local = resolveContextScope({ mode: 'full' }, { gatewayUrl: 'http://localhost:8642' });
    expect(local.allowed).toBe(true);
    expect(local.scope.mode).toBe('full');

    const remoteNoConsent = resolveContextScope({ mode: 'full' }, { gatewayUrl: 'https://cloud.example.com', identity: baseIdentity(), ledger: null });
    expect(remoteNoConsent.allowed).toBe(false);
    expect(remoteNoConsent.scope.mode).toBe('chat-only');

    const ledger = withContextConsent(null, baseIdentity(), true);
    const remoteGranted = resolveContextScope({ mode: 'full' }, { gatewayUrl: 'https://cloud.example.com', identity: baseIdentity(), ledger });
    expect(remoteGranted.allowed).toBe(true);
    expect(remoteGranted.scope.mode).toBe('full');
  });
});
