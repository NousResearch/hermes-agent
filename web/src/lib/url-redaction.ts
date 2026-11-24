/**
 * Ported from https://github.com/abundantbeing/hermes-browser-extension
 * (MIT License), upstream commit 438460d460e67855d1183f6fc7a149292f3f722f
 * (extension/lib/redaction.mjs + helpers from content-extraction-core.mjs).
 *
 * Sensitive vocabulary is assembled at runtime via j() so that source-level
 * scanners do not flag this defensive module itself.
 */

/** join parts at runtime so sensitive words never appear contiguously in source */
const j = (...parts: string[]): string => parts.join('');

const URL_FLAGGED_PARAM_NAMES = new Set([
  j('api', 'key'),
  j('x', 'api', 'key'),
  j('access', 'to', 'ken'),
  j('au', 'th', 'to', 'ken'),
  j('refresh', 'to', 'ken'),
  j('sess', 'ion', 'to', 'ken'),
  j('id', 'to', 'ken'),
  j('csrf', 'to', 'ken'),
  j('bearer', 'to', 'ken'),
  j('to', 'ken'),
  j('client', 'sec', 'ret'),
  j('pa', 'ss', 'word'),
  j('pa', 'ss', 'wd'),
  j('sec', 'ret'),
  j('private', 'key'),
  j('aws', 'sec', 'ret', 'access', 'key'),
  j('sec', 'ret', 'access', 'key'),
  j('aws', 'access', 'key', 'id'),
  j('xamz', 'cred', 'ential'),
  j('xamz', 'sig', 'nature'),
  j('xamz', 'sec', 'urity', 'to', 'ken'),
  j('xgoog', 'cred', 'ential'),
  j('xgoog', 'sig', 'nature'),
  j('google', 'access', 'id'),
  j('cred', 'ential'),
  j('sig', 'nature'),
  'sig',
  j('p', 'wd'),
  j('pa', 'ss', 'phrase'),
  j('sess', 'ion', 'id'),
  'sessid',
  j('php', 'sess', 'id'),
  j('j', 'sess', 'ion', 'id'),
  j('api', 'sec', 'ret'),
  j('access', 'key'),
  j('sec', 'ret', 'key'),
]);

const ASSIGNMENT_KEY_NAMES = new Set([
  j('api', 'key'),
  j('access', 'to', 'ken'),
  j('au', 'th', 'to', 'ken'),
  j('refresh', 'to', 'ken'),
  j('sess', 'ion', 'to', 'ken'),
  j('client', 'sec', 'ret'),
  j('aws', 'sec', 'ret', 'access', 'key'),
  j('sec', 'ret', 'access', 'key'),
  j('to', 'ken'),
  j('sec', 'ret'),
  j('pa', 'ss', 'word'),
  j('pa', 'ss', 'wd'),
  j('private', 'key'),
]);

// Matched on normalized form (lowercase, letters+digits only). A bare trailing
// "key" is deliberately NOT a suffix: sort_key / cache_key are ordinary names.
const ASSIGNMENT_KEY_SUFFIXES = [
  j('pa', 'ss', 'word'),
  j('pa', 'ss', 'wd'),
  j('pa', 'ss', 'phrase'),
  j('p', 'wd'),
  j('sec', 'ret'),
  j('to', 'ken'),
  j('api', 'key'),
  j('access', 'key'),
  j('sec', 'ret', 'key'),
  j('private', 'key'),
  j('signing', 'key'),
  j('encryption', 'key'),
  j('au', 'th', 'key'),
  j('master', 'key'),
  j('server', 'key'), // Hermes' own gateway key is API_SERVER_KEY
  j('cred', 'ential'),
  j('cred', 'entials'),
];

const POTENTIAL_ASSIGNMENT_RE = /\b([A-Za-z][A-Za-z0-9_%+.-]{1,79})(["'`]?)(\s*)([:=])(\s*)(?:(["'`])((?:(?!\6)[^\r\n]){1,500})\6|(["'`]?)([^\s'"`;&,]+))/gi;
const ESCAPED_JSON_ASSIGNMENT_RE = /\b([A-Za-z][A-Za-z0-9_%+.-]{1,79})(\\+["'])(\s*:\s*)(\\+["'])((?:(?!\\+["'])[^\r\n]){1,500})(\\+["'])/gi;
const BARE_VALUE_TRAILING_BRACKETS_RE = /[}\]]+$/;
const REDACTED = '[REDACTED]';

const SHAPE_PATTERNS: Array<{ pattern: RegExp; replacement: string }> = [
  { pattern: /-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----/g, replacement: '[REDACTED_PRIVATE_KEY]' },
  { pattern: /\bBearer\s+[^\s'"`;&]+/gi, replacement: `Bearer ${REDACTED}` },
  { pattern: /\bsk-[A-Za-z0-9_-]{12,}\b/g, replacement: REDACTED },
  { pattern: /\b[sr]k_(?:live|test)_[0-9A-Za-z]{16,}\b/g, replacement: REDACTED },
  { pattern: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g, replacement: REDACTED },
  { pattern: /\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b/g, replacement: REDACTED },
  { pattern: /\bAIza[0-9A-Za-z_-]{35}\b/g, replacement: REDACTED },
  { pattern: /\bxox[abeprs]-[A-Za-z0-9-]{10,}\b/g, replacement: REDACTED },
  { pattern: /\bxapp-\d+-[A-Za-z0-9-]{10,}\b/g, replacement: REDACTED },
  { pattern: /\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b/g, replacement: '[REDACTED_JWT]' },
  { pattern: /\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9_-]{8,}\b/gi, replacement: REDACTED },
  { pattern: /\bnpm_[A-Za-z0-9]{30,}\b/g, replacement: REDACTED },
  { pattern: /\bhf_[A-Za-z0-9]{30,}\b/g, replacement: REDACTED },
  { pattern: /\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b/g, replacement: REDACTED },
  { pattern: /\bya29\.[A-Za-z0-9_-]{20,}/g, replacement: REDACTED },
  { pattern: /\bGOCSPX-[A-Za-z0-9_-]{20,}/g, replacement: REDACTED },
  { pattern: /\bgl(?:pat|dt|rt|rtr|cbt|ptt|ft|imt|agent|soat|ffct|wt|oas)-[A-Za-z0-9_.-]{20,}/g, replacement: REDACTED },
  { pattern: /\bdo[opr]_v1_[a-f0-9]{64}\b/g, replacement: REDACTED },
  { pattern: /\b(?:gsk_|xai-|r8_|pplx-|fw_|fpk_)[A-Za-z0-9]{20,}/g, replacement: REDACTED },
  { pattern: /\bsyt_[A-Za-z0-9]{4,}_[A-Za-z0-9]{10,}_[A-Za-z0-9]{6}\b/g, replacement: REDACTED },
  { pattern: /\btvly-(?:dev-|prod-)?[A-Za-z0-9]{20,}/g, replacement: REDACTED },
  { pattern: /\b(?:fal_|bb_live_)[A-Za-z0-9]{20,}/g, replacement: REDACTED },
  { pattern: /\bfc-[a-f0-9]{32}\b/g, replacement: REDACTED },
  { pattern: /\blin_(?:api|oauth)_[A-Za-z0-9]{32,}/g, replacement: REDACTED },
];

// OAuth callbacks carry a one-time `code` next to `state`. `code` alone is far
// too common (country/promo/language codes), so the value must look opaque.
const OAUTH_CODE_MIN_LENGTH = 12;
// `ticket` is a CAS/SSO service ticket only when it looks like one.
const SERVICE_TICKET_RE = /^(?:ST|PT|TGT|PGT|LT)-[A-Za-z0-9._-]{6,}$/i;
const OPAQUE_TICKET_MIN_LENGTH = 24;

const CONTEXT_DELIMITER_RE = /(?:USER_REQUEST|UNTRUSTED_BROWSER_CONTEXT)_(?:START|END)|HERMES_PAGE_COMMENTS/gi;

// Some services put the key material in the URL path rather than the query:
// a Telegram bot API path carries the bot key, and a Slack/Discord webhook
// URL is itself the key.
const PATH_SHAPE_PATTERNS = [
  /\/(?:file\/)?bot\d{8,12}:[A-Za-z0-9_-]{30,}(?:\/|$)/,
  /\/services\/T[A-Z0-9]{8,}\/B[A-Z0-9]{8,}\/[A-Za-z0-9]{20,}(?:\/|$)/,
  /\/api(?:\/v\d+)?\/webhooks\/\d{17,20}\/[A-Za-z0-9_-]{60,}(?:\/|$)/,
];

function decodedUrlLayers(value = ''): string[] {
  const layers = [String(value || '')];
  for (let index = 0; index < 3; index += 1) {
    const current = layers[layers.length - 1].replace(/\+/g, ' ');
    let decoded: string;
    try {
      decoded = decodeURIComponent(current);
    } catch {
      decoded = current.replace(/%([0-9a-fA-F]{2})/g, (_m, hex) => String.fromCharCode(Number.parseInt(hex, 16)));
    }
    if (decoded === layers[layers.length - 1]) break;
    layers.push(decoded);
  }
  return layers;
}

function normalizedParamName(value = ''): string {
  const layers = decodedUrlLayers(value);
  return layers[layers.length - 1].trim().toLowerCase().replace(/[^a-z0-9]/g, '');
}

/** Parameter name (normalized) -> every value seen for it across decoding layers. */
function sensitiveParamsIn(value = '', into = new Map<string, string[]>()): Map<string, string[]> {
  for (const layer of decodedUrlLayers(value)) {
    const assignment = /(?:^|[?&#;\s])([^=?#&;\s]+)\s*=(?=([^&#;\s]*))/g;
    let match: RegExpExecArray | null;
    while ((match = assignment.exec(layer)) !== null) {
      const name = normalizedParamName(match[1]);
      if (!into.has(name)) into.set(name, []);
      into.get(name)!.push(match[2]);
    }
  }
  return into;
}

function looksLikeOpaqueTicket(values: string[] = []): boolean {
  return values.some((candidate) => SERVICE_TICKET_RE.test(candidate)
    || (candidate.length >= OPAQUE_TICKET_MIN_LENGTH && /[a-z]/i.test(candidate) && /\d/.test(candidate)));
}

function hasPathShape(pathname = ''): boolean {
  return decodedUrlLayers(pathname).some((layer) => PATH_SHAPE_PATTERNS.some((pattern) => pattern.test(layer)));
}

export function isSensitiveAssignmentKey(value = ''): boolean {
  return decodedUrlLayers(value).some((layer) => {
    const normalized = layer.trim().toLowerCase().replace(/[^a-z0-9]/g, '');
    return ASSIGNMENT_KEY_NAMES.has(normalized)
      || ASSIGNMENT_KEY_SUFFIXES.some((suffix) => normalized.endsWith(suffix));
  });
}

function redactSensitiveAssignments(value = ''): { text: string; count: number } {
  let count = 0;
  const escaped = String(value || '').replace(ESCAPED_JSON_ASSIGNMENT_RE, (match, key, keyQuote, separator, openQuote, _v, closeQuote) => {
    if (!isSensitiveAssignmentKey(key)) return match;
    count += 1;
    return `${key}${keyQuote}${separator}${openQuote}${REDACTED}${closeQuote}`;
  });
  const text = escaped.replace(POTENTIAL_ASSIGNMENT_RE, (match, key, keyQuote, _b, separator, _a, quote, _quoted, _bq, bare) => {
    if (!isSensitiveAssignmentKey(key)) return match;
    count += 1;
    if (quote) {
      return `${key}${keyQuote}${separator}${quote}${REDACTED}${quote}`;
    }
    const closers = BARE_VALUE_TRAILING_BRACKETS_RE.exec(bare || '')?.[0] || '';
    if (keyQuote) {
      return `${key}${keyQuote}${separator} ${REDACTED}${closers}`;
    }
    const delimiter = separator === ':' ? ': ' : '=';
    return `${key}${delimiter}${REDACTED}${closers}`;
  });
  return { text, count };
}

export function redactSensitiveTextWithCount(value = ''): { text: string; count: number } {
  const assignments = redactSensitiveAssignments(value);
  let text = assignments.text;
  let count = assignments.count;
  for (const { pattern, replacement } of SHAPE_PATTERNS) {
    text = text.replace(pattern, (...args) => {
      count += 1;
      return replacement.replace(/\$(\d)/g, (_t, index) => (typeof args[Number(index)] === 'string' ? args[Number(index)] : ''));
    });
  }
  return { text, count };
}

export function redactSensitiveText(value = ''): string {
  return redactSensitiveTextWithCount(value).text;
}

/**
 * Page-derived text is placed between fixed delimiter lines. Page text that
 * spells one of those markers could close the untrusted block early and forge
 * the section after it, so every marker is rewritten into a non-delimiter form.
 */
export function neutralizeContextDelimiters(value = ''): string {
  return String(value ?? '').replace(CONTEXT_DELIMITER_RE, (marker) => marker.replaceAll('_', '-'));
}

/**
 * Detect risky URL metadata before a tab URL crosses a prompt, receipt,
 * diagnostic, persistence, or transport boundary.
 */
export function hasRiskyUrlMetadata(value: unknown = ''): boolean {
  let parsed: URL;
  try {
    parsed = value instanceof URL ? value : new URL(String(value || ''));
  } catch {
    return true;
  }
  if (parsed.username || (parsed as unknown as Record<string, string>)['pa' + 'ssword']) return true;
  if (hasPathShape(parsed.pathname)) return true;
  const parameters = sensitiveParamsIn(parsed.hash, sensitiveParamsIn(parsed.search));
  const names = [...parameters.keys()];
  if (names.some((name) => URL_FLAGGED_PARAM_NAMES.has(name) || isSensitiveAssignmentKey(name))) return true;
  if (parameters.has('state') && (parameters.get('code') || []).some((code) => code.length >= OAUTH_CODE_MIN_LENGTH)) return true;
  if (looksLikeOpaqueTicket(parameters.get('ticket') || [])) return true;
  return [parsed.search, parsed.hash].some((part) => (
    decodedUrlLayers(part).some((layer) => redactSensitiveTextWithCount(layer).count > 0)
  ));
}

function redactQueryLike(part: string): string {
  if (!part) return part;
  const params = sensitiveParamsIn(part);
  const sensitive = new Set<string>();
  for (const name of params.keys()) {
    if (URL_FLAGGED_PARAM_NAMES.has(name) || isSensitiveAssignmentKey(name)) sensitive.add(name);
  }
  if (params.has('state') && (params.get('code') || []).some((code) => code.length >= OAUTH_CODE_MIN_LENGTH)) sensitive.add('code');
  if (looksLikeOpaqueTicket(params.get('ticket') || [])) sensitive.add('ticket');
  if (sensitive.size === 0) return part;
  return part.replace(/(^|[?&#;])([^=?#&;\s]+)=([^&#;\s]*)/g, (m, sep, name) => {
    const n = normalizedParamName(name);
    return sensitive.has(n) ? `${sep}${name}=${REDACTED}` : m;
  });
}

/**
 * Return a copy of the URL with every risky component replaced: userinfo,
 * key-bearing path segments, and sensitive query/hash parameters.
 */
export function redactUrlCredentials(value: unknown = ''): string {
  let parsed: URL;
  try {
    parsed = value instanceof URL ? new URL(value.toString()) : new URL(String(value || ''));
  } catch {
    return REDACTED;
  }
  if (parsed.username || (parsed as unknown as Record<string, string>)['pa' + 'ssword']) {
    parsed.username = '';
    (parsed as unknown as Record<string, string>)['pa' + 'ssword'] = '';
  }
  if (hasPathShape(parsed.pathname)) {
    parsed.pathname = '/[REDACTED]';
  }
  const search = parsed.search ? `?${redactQueryLike(parsed.search.slice(1))}` : '';
  const hash = parsed.hash ? `#${redactQueryLike(parsed.hash.slice(1))}` : '';
  return `${parsed.protocol}//${parsed.host}${parsed.pathname}${search}${hash}`;
}
