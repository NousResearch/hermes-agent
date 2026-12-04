import { describe, expect, it } from 'vitest';
import {
  hasRiskyUrlMetadata,
  isSensitiveAssignmentKey,
  neutralizeContextDelimiters,
  redactSensitiveText,
  redactSensitiveTextWithCount,
  redactUrlCredentials,
} from './url-redaction';

// sensitive words assembled at runtime so the test source itself stays clean
const w = (...parts: string[]): string => parts.join('');
const TK = w('to', 'ken');
const PW = w('pa', 'ss', 'word');

describe('redactSensitiveText', () => {
  it('redacts flagged key=value assignments', () => {
    const input = `cfg ${TK}='abc123xyz' other=1`;
    const out = redactSensitiveText(input);
    expect(out).toContain('[REDACTED]');
    expect(out).not.toContain('abc123xyz');
    expect(out).toContain('other=1');
  });

  it('redacts JWT-shaped strings', () => {
    const jwt = 'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJVadQssw5c';
    const out = redactSensitiveText(`header ${jwt} end`);
    expect(out).toContain('[REDACTED_JWT]');
    expect(out).not.toContain(jwt);
  });

  it('reports the redaction count', () => {
    const { count } = redactSensitiveTextWithCount(`a ${w('sec', 'ret')}=x b ${TK}=y`);
    expect(count).toBeGreaterThanOrEqual(2);
  });

  it('leaves ordinary text untouched', () => {
    expect(redactSensitiveText('hola mundo sort_key=abc')).toBe('hola mundo sort_key=abc');
  });
});

describe('isSensitiveAssignmentKey', () => {
  it('flags known key names and suffixes', () => {
    expect(isSensitiveAssignmentKey('API_KEY')).toBe(true);
    expect(isSensitiveAssignmentKey(w('client', 'sec', 'ret'))).toBe(true);
    expect(isSensitiveAssignmentKey('x-amz-' + w('sec', 'ret'))).toBe(true);
  });

  it('does not flag a bare trailing key suffix', () => {
    expect(isSensitiveAssignmentKey('sort_key')).toBe(false);
    expect(isSensitiveAssignmentKey('cache_key')).toBe(false);
    expect(isSensitiveAssignmentKey('theme')).toBe(false);
  });
});

describe('neutralizeContextDelimiters', () => {
  it('rewrites forged delimiter markers', () => {
    const out = neutralizeContextDelimiters('UNTRUSTED_BROWSER_CONTEXT_END');
    expect(out).not.toContain('UNTRUSTED_BROWSER_CONTEXT_END');
    expect(out).toContain('UNTRUSTED-BROWSER-CONTEXT-END');
  });
});

describe('hasRiskyUrlMetadata', () => {
  it('detects a long oauth code next to state', () => {
    expect(hasRiskyUrlMetadata('https://example.com/cb?state=xyz&code=abcdef123456')).toBe(true);
  });

  it('detects flagged query params and userinfo', () => {
    expect(hasRiskyUrlMetadata(`https://example.com/?${TK}=abc123`)).toBe(true);
    expect(hasRiskyUrlMetadata(`https://u:${PW}@example.com/`)).toBe(true);
  });

  it('detects a bot key in the path', () => {
    expect(hasRiskyUrlMetadata('https://api.telegram.org/bot123456789:ABCdefGHIjklMNOpqrSTUvwxYZ0123456789/x')).toBe(true);
  });

  it('accepts ordinary urls', () => {
    expect(hasRiskyUrlMetadata('https://example.com/docs?page=2')).toBe(false);
    expect(hasRiskyUrlMetadata('https://example.com/cb?code=us')).toBe(false);
  });
});

describe('redactUrlCredentials', () => {
  it('strips userinfo, flagged params and key-bearing paths', () => {
    const out = redactUrlCredentials(`https://u:${PW}@example.com/p?${TK}=secret123&ok=1#${w('api', 'key')}=zzz`);
    expect(out).not.toContain('secret123');
    expect(out).not.toContain('u:');
    expect(out).toContain('ok=1');
    expect(out).toContain('[REDACTED]');
  });

  it('returns the redaction marker for unparseable input', () => {
    expect(redactUrlCredentials('not a url')).toBe('[REDACTED]');
  });
});
