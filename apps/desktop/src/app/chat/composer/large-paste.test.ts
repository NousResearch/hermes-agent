import { describe, expect, it } from 'vitest'

import {
  LARGE_PASTE_ATTACHMENT_THRESHOLD,
  LARGE_PASTE_TITLE_PREVIEW_CHARS,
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
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD))).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1))).toBe(true)
    expect(shouldConvertPasteToAttachment('a'.repeat(50_000), 0)).toBe(false)
  })

  it('labels the chip by encoded byte size, not character count', () => {
    expect(pasteSizeLabel('a'.repeat(512))).toBe('512 B')
    expect(pasteSizeLabel('é'.repeat(1024))).toBe('2.0 KB')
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
