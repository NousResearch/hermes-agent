/**
 * Ported from https://github.com/abundantbeing/hermes-browser-extension
 * (MIT License), upstream commit 438460d460e67855d1183f6fc7a149292f3f722f
 * (extension/lib/context-consent.mjs, external deps inlined).
 */
import { isLoopbackHost } from './private-host';

const j = (...parts: string[]): string => parts.join('');

export const CONTEXT_CONSENT_SCHEMA_VERSION = 1;
export const CONTEXT_CONSENT_STORAGE_KEY = 'hermesBrowserContextConsentLedger';
export const MAX_CONTEXT_CONSENT_ENTRIES = 64;

export interface ConsentIdentity {
  schemaVersion: number;
  origin: string;
  principal: string;
  profile: string;
  controller: string;
  transport: string;
}

export interface ConsentRecord extends ConsentIdentity {
  granted: boolean;
  updatedAt: number;
  grantedAt?: number;
  revokedAt?: number;
}

export interface ConsentLedger {
  version: number;
  entries: Record<string, ConsentRecord>;
}

function cleanIdentityPart(value = '', fallback = ''): string {
  const text = String(value ?? '').trim();
  return text || fallback;
}

/** Origin of a gateway URL, or '' when unusable or carrying inline login data. */
export function normalizeContextConsentOrigin(raw = ''): string {
  try {
    const url = new URL(String(raw || '').trim());
    if (!['http:', 'https:', 'file:'].includes(url.protocol) || url.username || url[j('pass', 'word')]) return '';
    return url.protocol === 'file:' ? 'file://' : url.origin;
  } catch {
    return '';
  }
}

export function dashboardPrincipalFromMe(payload: Record<string, unknown> = {}): string {
  const userId = cleanIdentityPart(payload?.user_id as string || payload?.userId as string);
  const provider = cleanIdentityPart(payload?.provider as string);
  if (!userId || !provider) return '';
  const orgId = cleanIdentityPart(payload?.org_id as string || payload?.orgId as string, '-');
  return `${provider}:${userId}:${orgId}`;
}

/** SHA-256 fingerprint (first 16 bytes, hex) of an API key; never stores the key. */
export async function fingerprintApiKey(value = '', cryptoImpl: Crypto = globalThis.crypto): Promise<string> {
  const text = String(value || '');
  if (!text || !cryptoImpl?.subtle?.digest) return '';
  const digest = await cryptoImpl.subtle.digest('SHA-256', new TextEncoder().encode(text));
  const bytes = Array.from(new Uint8Array(digest).slice(0, 16));
  return `sha256:${bytes.map((byte) => byte.toString(16).padStart(2, '0')).join('')}`;
}

export function contextConsentIdentity({
  gatewayUrl = '',
  principal = '',
  profile = '',
  controller = '',
  transport = '',
}: {
  gatewayUrl?: string;
  principal?: string;
  profile?: string;
  controller?: string;
  transport?: string;
} = {}): ConsentIdentity | null {
  const origin = normalizeContextConsentOrigin(gatewayUrl);
  const normalizedPrincipal = cleanIdentityPart(principal);
  const normalizedController = cleanIdentityPart(controller);
  if (!origin || !normalizedPrincipal || !normalizedController) return null;
  return {
    schemaVersion: CONTEXT_CONSENT_SCHEMA_VERSION,
    origin,
    principal: normalizedPrincipal,
    profile: cleanIdentityPart(profile, 'default'),
    controller: normalizedController,
    transport: cleanIdentityPart(transport, 'unknown'),
  };
}

export function contextConsentKey(identity: ConsentIdentity | null): string {
  if (!identity) return '';
  const normalized = contextConsentIdentity({
    gatewayUrl: identity.origin,
    principal: identity.principal,
    profile: identity.profile,
    controller: identity.controller,
    transport: identity.transport,
  });
  if (!normalized) return '';
  return JSON.stringify([
    normalized.schemaVersion,
    normalized.origin,
    normalized.principal,
    normalized.profile,
    normalized.controller,
    normalized.transport,
  ]);
}

export function normalizeContextConsentLedger(value: unknown = null): ConsentLedger {
  const entries: Record<string, ConsentRecord> = {};
  const source = (value as ConsentLedger | null)?.entries && typeof (value as ConsentLedger).entries === 'object'
    ? (value as ConsentLedger).entries
    : {};
  for (const [key, record] of Object.entries(source)) {
    if (!record || typeof record !== 'object' || typeof record.granted !== 'boolean') continue;
    const identity = contextConsentIdentity({
      gatewayUrl: record.origin,
      principal: record.principal,
      profile: record.profile,
      controller: record.controller,
      transport: record.transport,
    });
    const canonicalKey = contextConsentKey(identity);
    if (!identity || !canonicalKey || canonicalKey !== key) continue;
    const updatedAt = Number.isFinite(Number(record.updatedAt))
      ? Number(record.updatedAt)
      : Number(record.grantedAt || record.revokedAt || 0);
    entries[key] = {
      granted: record.granted,
      updatedAt,
      ...(record.granted ? { grantedAt: Number(record.grantedAt || updatedAt || 0) } : { revokedAt: Number(record.revokedAt || updatedAt || 0) }),
      ...identity,
    };
  }
  const ordered = Object.entries(entries)
    .sort(([, left], [, right]) => Number(right.updatedAt || 0) - Number(left.updatedAt || 0))
    .slice(0, MAX_CONTEXT_CONSENT_ENTRIES);
  return {
    version: CONTEXT_CONSENT_SCHEMA_VERSION,
    entries: Object.fromEntries(ordered),
  };
}

export function consentGrantedForIdentity(ledger: unknown = null, identity: ConsentIdentity | null): boolean {
  const key = contextConsentKey(identity);
  if (!key) return false;
  return normalizeContextConsentLedger(ledger).entries[key]?.granted === true;
}

export function withContextConsent(ledger: unknown = null, identity: ConsentIdentity | null, granted = false, now = Date.now()): ConsentLedger {
  const normalizedLedger = normalizeContextConsentLedger(ledger);
  const key = contextConsentKey(identity);
  if (!key || !identity) return normalizedLedger;
  const updatedAt = Number.isFinite(Number(now)) ? Number(now) : Date.now();
  const entries = {
    ...normalizedLedger.entries,
    [key]: {
      granted: Boolean(granted),
      updatedAt,
      ...(granted ? { grantedAt: updatedAt } : { revokedAt: updatedAt }),
      ...identity,
    },
  };
  return normalizeContextConsentLedger({
    version: CONTEXT_CONSENT_SCHEMA_VERSION,
    entries,
  });
}

export function mergeContextConsentLedgers(...ledgers: unknown[]): ConsentLedger {
  const entries: Record<string, ConsentRecord> = {};
  for (const ledger of ledgers) {
    for (const [key, record] of Object.entries(normalizeContextConsentLedger(ledger).entries)) {
      if (!entries[key] || Number(record.updatedAt || 0) >= Number(entries[key].updatedAt || 0)) entries[key] = record;
    }
  }
  return normalizeContextConsentLedger({ version: CONTEXT_CONSENT_SCHEMA_VERSION, entries });
}

/** Consent is only needed for non-local gateways; loopback needs none. */
export function consentRequiredForConnection({ gatewayUrl = '' }: { gatewayUrl?: string } = {}): boolean {
  const origin = normalizeContextConsentOrigin(gatewayUrl);
  if (!origin) return false;
  try {
    return !isLoopbackHost(new URL(origin).hostname);
  } catch {
    return true;
  }
}

export type ContextScopeMode = 'full' | 'chat-only' | 'off';

export interface ContextScopeDecision {
  allowed: boolean;
  reason: string;
  scope: { mode: ContextScopeMode };
  identity: ConsentIdentity | null;
}

/**
 * Decide whether page context may be shared for a connection. Local gateways
 * are allowed by default; remote ones require a granted ledger entry, and
 * without consent the scope degrades to chat-only.
 */
export function resolveContextScope(
  scope: { mode?: string } = {},
  { gatewayUrl = '', identity = null, ledger = null }: { gatewayUrl?: string; identity?: ConsentIdentity | null; ledger?: unknown } = {},
): ContextScopeDecision {
  const requested: { mode: ContextScopeMode } = { mode: scope.mode === 'full' || scope.mode === 'off' ? scope.mode : 'chat-only' };
  if (!consentRequiredForConnection({ gatewayUrl })) {
    return { allowed: true, reason: 'loopback', scope: requested, identity: null };
  }
  const allowed = consentGrantedForIdentity(ledger, identity);
  return {
    allowed,
    reason: allowed ? 'granted' : (identity ? 'consent-required' : 'principal-unavailable'),
    scope: allowed ? requested : { mode: 'chat-only' },
    identity,
  };
}
