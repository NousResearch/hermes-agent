import { describe, expect, it, onTestFinished, vi } from 'vitest'

import {
  LARGE_PASTE_ATTACHMENT_THRESHOLD,
  LARGE_PASTE_MAX_BYTES,
  LARGE_PASTE_TITLE_PREVIEW_CHARS,
  normalizeLargePasteAttachmentThreshold,
  oversizedPasteBytes,
  pasteSizeLabel,
  pasteTitlePreview,
  shouldConvertPasteToAttachment
} from './large-paste'

/** A UTF-16 string whose final code unit is an unpaired high surrogate. */
function endsWithLoneHighSurrogate(value: string): boolean {
  const last = value.charCodeAt(value.length - 1)

  return last >= 0xd8_00 && last <= 0xdb_ff
}

describe('large paste policy', () => {
  it('converts only pastes strictly past the threshold', () => {
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD - 1))).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD))).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1))).toBe(true)
  })

  it('attaches a paste that starts with a command sooner, so Enter does not run it', () => {
    const transcript = '\n/new\n' + 'a'.repeat(3_000)

    expect(shouldConvertPasteToAttachment(transcript)).toBe(true)
    expect(shouldConvertPasteToAttachment(transcript.replace('/new', '/usr/bin'))).toBe(false)
  })

  it('honors custom thresholds and allows conversion to be disabled', () => {
    expect(shouldConvertPasteToAttachment('a'.repeat(11_700), 50_000)).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(50_000), 50_000)).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(50_001), 50_000)).toBe(true)
    expect(shouldConvertPasteToAttachment('a'.repeat(100_001), 0)).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(100_000), 100_000)).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(100_001), 100_000)).toBe(true)
  })

  it.each([0, '0', 1, '50000', 100_000])('accepts a threshold of %s', value => {
    expect(normalizeLargePasteAttachmentThreshold(value)).toBe(Number(value))
  })

  it.each([undefined, null, '', ' ', 'invalid', false, [], -1, 1.5, NaN, Infinity, 100_001])(
    'retains the default for invalid preference %s',
    value => {
      expect(normalizeLargePasteAttachmentThreshold(value)).toBe(LARGE_PASTE_ATTACHMENT_THRESHOLD)
    }
  )

  it('labels the chip by encoded byte size, not character count', () => {
    expect(pasteSizeLabel('a'.repeat(512))).toBe('512 B')
    expect(pasteSizeLabel('é'.repeat(1024))).toBe('2.0 KB')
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

describe('paste title preview', () => {
  it('drops an astral character whose surrogate pair straddles the cut (#150281)', () => {
    // The reported shape: the boundary landed between the two code units of 🧩, and the
    // half pair that survived became `title_preview` — then aborted the admission's bind.
    const preview = pasteTitlePreview(`${'a'.repeat(LARGE_PASTE_TITLE_PREVIEW_CHARS - 1)}🧩 tail`)

    expect(preview).toBe('a'.repeat(LARGE_PASTE_TITLE_PREVIEW_CHARS - 1))
    expect(endsWithLoneHighSurrogate(preview)).toBe(false)
  })
})
