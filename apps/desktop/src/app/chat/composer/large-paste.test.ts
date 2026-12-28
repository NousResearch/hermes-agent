import { describe, expect, it, onTestFinished, vi } from 'vitest'

import {
  LARGE_PASTE_ATTACHMENT_THRESHOLD,
  LARGE_PASTE_MAX_BYTES,
  oversizedPasteBytes,
  pasteSizeLabel,
  shouldConvertPasteToAttachment
} from './large-paste'

describe('large paste policy', () => {
  it('converts only pastes strictly past the threshold', () => {
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD))).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1))).toBe(true)
  })

  it('attaches a paste that starts with a command sooner, so Enter does not run it', () => {
    const transcript = '\n/new\n' + 'a'.repeat(3_000)

    expect(shouldConvertPasteToAttachment(transcript)).toBe(true)
    expect(shouldConvertPasteToAttachment(transcript.replace('/new', '/usr/bin'))).toBe(false)
  })

  it('labels the chip by encoded byte size, not character count', () => {
    expect(pasteSizeLabel('a'.repeat(512))).toBe('512 B')
    expect(pasteSizeLabel('\u00e9'.repeat(1024))).toBe('2.0 KB')
  })

  it.each([
    ['one-byte', 'x', 1],
    ['two-byte', 'é', 2],
    ['three-byte', '漢', 3],
    ['four-byte', '🙂', 4]
  ])('applies the byte cap exactly to %s characters', (_name, char, bytes) => {
    const fits = Math.floor(LARGE_PASTE_MAX_BYTES / bytes)

    expect(oversizedPasteBytes(char.repeat(fits))).toBeNull()
    expect(oversizedPasteBytes(char.repeat(fits + 1))).toBe((fits + 1) * bytes)
  })

  it('settles an ordinary paste without encoding a copy of it', () => {
    const encode = vi.spyOn(TextEncoder.prototype, 'encode')
    onTestFinished(() => encode.mockRestore())

    expect(oversizedPasteBytes('漢'.repeat(100_000))).toBeNull()
    expect(encode).not.toHaveBeenCalled()
  })
})
