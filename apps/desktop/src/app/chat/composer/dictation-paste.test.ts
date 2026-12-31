import { afterEach, describe, expect, it, vi } from 'vitest'

import { isDictationPasteShape, sendIfDictatedPaste } from './dictation-paste'

afterEach(() => vi.unstubAllGlobals())

function stubClipboard(probe?: () => Promise<boolean>) {
  const clipboardIsDictation = probe && vi.fn(probe)
  vi.stubGlobal('window', { hermesDesktop: { clipboardIsDictation } })

  return clipboardIsDictation
}

describe('isDictationPasteShape', () => {
  it('accepts the leading-space transcripts dictation apps paste', () => {
    expect(isDictationPasteShape(' test 1, 2, 3. ')).toBe(true)
    expect(isDictationPasteShape(' Test 1, 2, 3.')).toBe(true)
  })

  it('rejects ordinary and empty pastes', () => {
    expect(isDictationPasteShape('hunter2')).toBe(false)
    expect(isDictationPasteShape('https://example.com')).toBe(false)
    expect(isDictationPasteShape('   ')).toBe(false)
    expect(isDictationPasteShape('\nline')).toBe(false)
  })
})

describe('sendIfDictatedPaste', () => {
  it('submits once, after the paste handler has finished', async () => {
    stubClipboard(async () => true)
    const submit = vi.fn()

    const sent = sendIfDictatedPaste(' hello there', submit)
    expect(submit).not.toHaveBeenCalled()

    await sent
    expect(submit).toHaveBeenCalledTimes(1)
  })

  it('leaves a concealed paste without a leading space in the draft', async () => {
    const probe = stubClipboard(async () => true)
    const submit = vi.fn()

    await sendIfDictatedPaste('hunter2', submit)
    expect(probe).not.toHaveBeenCalled()
    expect(submit).not.toHaveBeenCalled()
  })

  it('does not submit an unmarked paste, a failed probe or an older shell', async () => {
    const submit = vi.fn()

    for (const probe of [async () => false, () => Promise.reject(new Error('x')), undefined]) {
      stubClipboard(probe)
      await sendIfDictatedPaste(' hello', submit)
    }

    expect(submit).not.toHaveBeenCalled()
  })
})
