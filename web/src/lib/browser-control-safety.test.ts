import { describe, expect, it } from 'vitest';
import {
  ApprovalGate,
  BROWSER_CONTROL_RISKS,
  classifyControlAction,
  classifyUrlRisk,
  fieldRefusalReason,
} from './browser-control-safety';

const w = (...parts: string[]): string => parts.join('');
const PW = w('pa', 'ss', 'word');
const PP = w('pa', 'y', 'pal');

describe('classifyUrlRisk', () => {
  it('flags restricted categories and inline login data', () => {
    expect(classifyUrlRisk(`https://www.${PP}.com/signin`)).toBe('restricted');
    expect(classifyUrlRisk('https://coinbase.com/trade')).toBe('restricted');
    expect(classifyUrlRisk('https://afip.gob.ar/')).toBe('restricted');
    expect(classifyUrlRisk(`https://u:${PW}@example.com/`)).toBe('restricted');
    expect(classifyUrlRisk('chrome://extensions')).toBe('restricted');
    expect(classifyUrlRisk('garbage')).toBe('restricted');
  });

  it('accepts ordinary public urls', () => {
    expect(classifyUrlRisk('https://example.com/docs')).toBe('ok');
    expect(classifyUrlRisk('http://blog.example.org/post/1')).toBe('ok');
  });
});

describe('classifyControlAction', () => {
  it('treats read/navigate actions as safe everywhere', () => {
    expect(classifyControlAction('browser_snapshot', { url: `https://${PP}.com/x` })).toBe(BROWSER_CONTROL_RISKS.SAFE);
    expect(classifyControlAction('browser_navigate', { url: 'https://example.com' })).toBe(BROWSER_CONTROL_RISKS.SAFE);
  });

  it('requires approval for other actions on public urls and blocks them on restricted ones', () => {
    expect(classifyControlAction('browser_close_all_tabs', { url: 'https://example.com' })).toBe(BROWSER_CONTROL_RISKS.APPROVAL);
    expect(classifyControlAction('browser_close_all_tabs', { url: `https://www.${PP}.com/x` })).toBe(BROWSER_CONTROL_RISKS.BLOCKED);
  });
});

describe('fieldRefusalReason', () => {
  it('refuses card and code fields by label or input type', () => {
    expect(fieldRefusalReason('Card number', 'text')).toBe('sensitive-card-field');
    expect(fieldRefusalReason('cvv', 'text')).toBe('sensitive-card-field');
    expect(fieldRefusalReason('one-time code', 'text')).toBe('sensitive-code-field');
    expect(fieldRefusalReason('Login', PW)).toBe('sensitive-login-field');
    expect(fieldRefusalReason(w('api', 'key'), 'text')).toBe('sensitive-login-field');
  });

  it('allows ordinary fields', () => {
    expect(fieldRefusalReason('Search', 'text')).toBe('');
    expect(fieldRefusalReason('', '')).toBe('');
  });
});

describe('ApprovalGate', () => {
  it('grants are single-use', () => {
    const gate = new ApprovalGate();
    gate.grant('a1', 'browser_close_all_tabs');
    expect(gate.has('a1')).toBe(true);
    expect(gate.consume('a1')).toBe(true);
    expect(gate.consume('a1')).toBe(false);
    expect(gate.has('a1')).toBe(false);
  });

  it('a pending request resolves when granted and fails when cancelled', async () => {
    const gate = new ApprovalGate();
    const pending = gate.request('r1', 'browser_click');
    expect(gate.pending().map((r) => r.approvalId)).toContain('r1');
    gate.grant('r1', 'browser_click');
    await expect(pending).resolves.toEqual({ ok: true });

    const cancelled = gate.request('r2', 'browser_click');
    expect(gate.cancel('r2')).toBe(true);
    await expect(cancelled).resolves.toEqual({ ok: false, error: 'approval_cancelled' });
  });

  it('consumes an existing grant instead of pending', async () => {
    const gate = new ApprovalGate();
    gate.grant('g1', 'x');
    await expect(gate.request('g1', 'x')).resolves.toEqual({ ok: true });
    expect(gate.count()).toBe(0);
  });

  it('fails closed on empty ids and clear() cancels everything', async () => {
    const gate = new ApprovalGate();
    await expect(gate.request('', 'x')).resolves.toEqual({ ok: false, error: 'approval_mismatch' });
    gate.grant('c1', 'x');
    const pending = gate.request('c2', 'y');
    expect(gate.clear()).toBe(2);
    await expect(pending).resolves.toEqual({ ok: false, error: 'approval_cancelled' });
    expect(gate.count()).toBe(0);
  });
});
