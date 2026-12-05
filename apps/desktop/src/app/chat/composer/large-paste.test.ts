import { describe, expect, it } from 'vitest'

import {
  BUSY_PASTE_INLINE_MAX_CHARS,
  LARGE_PASTE_ATTACHMENT_THRESHOLD,
  pasteSizeLabel,
  shouldAttachPaste,
  shouldConvertPasteToAttachment
} from './large-paste'

describe('large paste policy', () => {
  it('converts only pastes strictly past the threshold', () => {
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD))).toBe(false)
    expect(shouldConvertPasteToAttachment('a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1))).toBe(true)
    expect(shouldConvertPasteToAttachment('a'.repeat(50_000), 0)).toBe(false)
  })

  it('keeps a bounded paste inline when a busy Enter would steer', () => {
    const large = 'a'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1)

    expect(shouldAttachPaste(large, false)).toBe(true)
    expect(shouldAttachPaste(large, true)).toBe(false)
    expect(shouldAttachPaste('a'.repeat(BUSY_PASTE_INLINE_MAX_CHARS), true)).toBe(false)
    expect(shouldAttachPaste('a'.repeat(BUSY_PASTE_INLINE_MAX_CHARS + 1), true)).toBe(true)
    expect(shouldAttachPaste('short', false)).toBe(false)
    expect(shouldAttachPaste(large, true, BUSY_PASTE_INLINE_MAX_CHARS - large.length)).toBe(false)
    expect(shouldAttachPaste(large, true, BUSY_PASTE_INLINE_MAX_CHARS - large.length + 1)).toBe(true)
  })

  it('labels the chip by encoded byte size, not character count', () => {
    expect(pasteSizeLabel('a'.repeat(512))).toBe('512 B')
    expect(pasteSizeLabel('\u00e9'.repeat(1024))).toBe('2.0 KB')
  })
})
