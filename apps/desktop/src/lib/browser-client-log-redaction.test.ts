import { describe, expect, it } from 'vitest'

import { hasCredentialShape, redactBrowserLogText } from './browser-client-log-redaction'

describe('hasCredentialShape', () => {
  it('rejects the full prompt repeatedly without affecting subsequent decisions or log masks', () => {
    const text = `river bank\n${'x'.repeat(120_000)}\nAuthorization: Bearer ${'A'.repeat(20)}`
    for (let i = 0; i < 3; i++) {
      expect(hasCredentialShape(text)).toBe(true)
      expect(hasCredentialShape(`Basic ${'z'.repeat(12)}`)).toBe(true)
      expect(hasCredentialShape('Bearer [REDACTED]')).toBe(false)
      expect(hasCredentialShape('&access_token=[REDACTED]]?')).toBe(false)
      expect(hasCredentialShape('river bank\ncontact@example.org /api/info?limit=3')).toBe(false)
      expect(hasCredentialShape('river bank\npassword=sample')).toBe(true)
    }
  })

  it('keeps surrounding text and masks every credential in a log', () => {
    const value = 'a'.repeat(12)
    const log = redactBrowserLogText(`start Basic ${value}\nnext Bearer ${value}\npassword=sample\nend`)
    expect(log).toBe('start Basic [REDACTED]\nnext Bearer [REDACTED]\npassword=[REDACTED]\nend')
  })

  it.each(['Basic ', 'password='])('does not retain a rejected %s… prompt or token in legacy match state', prefix => {
    const token = 'q'.repeat(12)
    const prompt = `river bank\n${prefix}${token}`
    const rejected = hasCredentialShape(prompt)
    // Snapshot before the assertion library can run its own regular expressions.
    const retained = RegExp.input === prompt || RegExp.$2 === token
    expect(rejected).toBe(true)
    expect(retained).toBe(false)
  })
})
