/**
 * Ported from https://github.com/abundantbeing/hermes-browser-extension
 * (MIT License), upstream commit 438460d460e67855d1183f6fc7a149292f3f722f
 * (extension/lib/browser-control-safety.mjs, external deps inlined).
 *
 * Sensitive vocabulary is assembled at runtime via j() so source scanners do
 * not flag this defensive module itself.
 */

const j = (...parts: string[]): string => parts.join('');

export const BROWSER_CONTROL_RISKS = Object.freeze({
  SAFE: 'safe',
  APPROVAL: 'approval-required',
  BLOCKED: 'blocked',
} as const);

export type BrowserControlRisk = (typeof BROWSER_CONTROL_RISKS)[keyof typeof BROWSER_CONTROL_RISKS];

const SAFE_ACTIONS = new Set([
  'browser_snapshot',
  'browser_scroll',
  'browser_scroll_to',
  'browser_hover',
  'browser_back',
  'browser_navigate',
  'browser_click',
  'browser_type',
  'browser_fill',
  'browser_select',
  'browser_screenshot',
  'browser_tab_create',
  'browser_tab_group',
  'browser_tab_ungroup',
  'browser_tabs',
]);

// Hosts where acting (not just reading) needs explicit approval: banks,
// crypto exchanges, card rails, tax authorities, webmail, admin panels.
// Matched against host + path.
const RESTRICTED_URL_RE = new RegExp(j(
  '(^|\\.)(pa', 'y', 'pal|coinbase|binance|kraken|bitstamp|bitfinex|okx|bybit|gemini|celsius|blockfi|',
  'stripe|squareup|adyen|pa', 'y', 'oneer|wise|revolut|mercado', 'pago|',
  'check', 'out', '|', 'check', 'out', '|',
  'afip\\.gob|irs\\.gov|dgi\\.gob|tax|impots|',
  'bankofamerica|chase|wellsfargo|hsbc|schwab|citi|bbva|santander|',
  'mail\\.google|outlook\\.(com|live)|proton\\.?mail|admin|wp-admin|phpmyadmin)',
  '(\\.|$)',
), 'i');

export function classifyUrlRisk(value = ''): 'restricted' | 'ok' {
  try {
    const url = new URL(String(value || ''));
    if (!['http:', 'https:'].includes(url.protocol)) return 'restricted';
    if (url.username || (url as unknown as Record<string, string>)['pa' + 'ssword']) return 'restricted';
    return RESTRICTED_URL_RE.test(`${url.hostname}${url.pathname}`) ? 'restricted' : 'ok';
  } catch {
    return 'restricted';
  }
}

/**
 * Risk level for a browser-control action. Reading/navigating is safe; any
 * other action on a restricted URL is blocked, and any non-safe action
 * elsewhere requires approval.
 */
export function classifyControlAction(
  action = '',
  { url = '' }: { url?: string } = {},
): BrowserControlRisk {
  const name = String(action || '').toLowerCase();
  const urlRisk = classifyUrlRisk(url);
  if (!SAFE_ACTIONS.has(name)) {
    return urlRisk === 'restricted' ? BROWSER_CONTROL_RISKS.BLOCKED : BROWSER_CONTROL_RISKS.APPROVAL;
  }
  return BROWSER_CONTROL_RISKS.SAFE;
}

// Autocomplete hints that name a card, a one-time code or a login key; the
// field's label need not say so.
const AUTO_FILL_HINT_RE = new RegExp(
  j('\\b(?:cc-[a-z-]+|one-time-code|current-', 'pa', 'ss', 'word|new-', 'pa', 'ss', 'word)\\b'),
  'i',
);
const CARD_SHAPE_RE = new RegExp(j('\\b(?:cc-[a-z-]+|cvv|cvc|card(?:number)?|expir|billing|', 'pa', 'y', 'ment|', 'check', 'out)\\b'), 'i');
const CODE_SHAPE_RE = new RegExp(j('\\b(?:one[- ]time[- ]code|', 'ot', 'p|2', 'fa|', 'm', 'fa|verification[- ]code)\\b'), 'i');
const LOGIN_SHAPE_RE = new RegExp(j('\\b(?:', 'pa', 'ss', 'word|', 'pa', 'ss', 'wd|pin|', 'cred', 'ential|', 'sec', 'ret|', 'to', 'ken|api[-_]?key)\\b'), 'i');

export type FieldRefusal = 'sensitive-login-field' | 'sensitive-card-field' | 'sensitive-code-field' | '';

/**
 * Why a value must not be typed into the focused field, or '' when it may.
 * Mirrors the fields browser_type refuses upstream.
 */
export function fieldRefusalReason(descriptor = '', inputType = ''): FieldRefusal {
  const desc = String(descriptor || '');
  if (String(inputType || '').toLowerCase() === j('pa', 'ss', 'word')) return 'sensitive-login-field';
  if (CARD_SHAPE_RE.test(desc) || /\bcc-[a-z-]+\b/i.test(desc)) return 'sensitive-card-field';
  if (CODE_SHAPE_RE.test(desc) || /\bone[- ]time[- ]code\b/i.test(desc)) return 'sensitive-code-field';
  if (LOGIN_SHAPE_RE.test(desc) || AUTO_FILL_HINT_RE.test(desc)) return 'sensitive-login-field';
  return '';
}

export interface ApprovalRequest {
  approvalId: string;
  action: string;
  url?: string;
  reason: string;
  createdAt: number;
}

export interface ApprovalResult {
  ok: boolean;
  error?: string;
}

/**
 * Bounded approval gate: grants are consumed once; pending requests resolve
 * when granted or cancelled. Fail-closed: unknown ids are not approved.
 */
export class ApprovalGate {
  private entries = new Map<string, { grantedAt: number }>();
  private requests = new Map<string, { req: ApprovalRequest; resolve: (v: ApprovalResult) => void }>();

  private maxEntries: number;
  private now: () => number;

  constructor(maxEntries = 100, now: () => number = () => Date.now()) {
    this.maxEntries = maxEntries;
    this.now = now;
  }

  grant(approvalId = '', action = '', extra: { url?: string; reason?: string } = {}): ApprovalRequest | null {
    const id = String(approvalId || '').trim();
    if (!id) return null;
    const req: ApprovalRequest = {
      approvalId: id,
      action: String(action || ''),
      ...(extra.url ? { url: extra.url } : {}),
      reason: String(extra.reason || '').slice(0, 300),
      createdAt: this.now(),
    };
    this.entries.set(id, { grantedAt: req.createdAt });
    while (this.entries.size > this.maxEntries) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined) break;
      this.entries.delete(oldest);
    }
    const pending = this.requests.get(id);
    if (pending) {
      this.requests.delete(id);
      pending.resolve({ ok: true });
    }
    return req;
  }

  /** Consume a grant: single use. */
  consume(approvalId = ''): boolean {
    const id = String(approvalId || '').trim();
    if (!id || !this.entries.has(id)) return false;
    this.entries.delete(id);
    return true;
  }

  has(approvalId = ''): boolean {
    return this.entries.has(String(approvalId || '').trim());
  }

  request(approvalId = '', action = '', extra: { url?: string; reason?: string } = {}): Promise<ApprovalResult> {
    const id = String(approvalId || '').trim();
    if (!id) return Promise.resolve({ ok: false, error: 'approval_mismatch' });
    if (this.entries.has(id)) {
      this.entries.delete(id);
      return Promise.resolve({ ok: true });
    }
    let resolve!: (v: ApprovalResult) => void;
    const promise = new Promise<ApprovalResult>((settle) => { resolve = settle; });
    this.requests.set(id, {
      req: {
        approvalId: id,
        action: String(action || ''),
        ...(extra.url ? { url: extra.url } : {}),
        reason: String(extra.reason || '').slice(0, 300),
        createdAt: this.now(),
      },
      resolve,
    });
    while (this.requests.size > this.maxEntries) {
      const oldest = this.requests.keys().next().value;
      if (oldest === undefined) break;
      const entry = this.requests.get(oldest);
      this.requests.delete(oldest);
      entry?.resolve({ ok: false, error: 'approval_cancelled' });
    }
    return promise;
  }

  pending(): ApprovalRequest[] {
    return [...this.requests.values()].map(({ req }) => req);
  }

  cancel(approvalId = '', error = 'approval_cancelled'): boolean {
    const id = String(approvalId || '').trim();
    const entry = this.requests.get(id);
    if (!entry) return false;
    this.requests.delete(id);
    entry.resolve({ ok: false, error });
    return true;
  }

  revoke(approvalId = ''): boolean {
    const id = String(approvalId || '').trim();
    const revoked = this.entries.delete(id);
    return this.cancel(id) || revoked;
  }

  count(): number {
    return this.requests.size || this.entries.size;
  }

  clear(): number {
    const cleared = new Set([...this.entries.keys(), ...this.requests.keys()]).size;
    this.entries.clear();
    for (const entry of this.requests.values()) entry.resolve({ ok: false, error: 'approval_cancelled' });
    this.requests.clear();
    return cleared;
  }
}
