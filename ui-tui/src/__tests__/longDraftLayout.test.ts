import { wrapAnsi } from '@hermes/ink'
import { expect, it, vi } from 'vitest'

import { composerViewport, cursorLayout } from '../lib/inputMetrics.js'

const COLS = 24

it('re-wraps only the edited line of a long draft', () => {
  const draft = Array.from({ length: 5000 }, (_, i) => `line ${i} with a few words that wrap`)
  composerViewport(draft.join('\n'), null, COLS, 40)

  // wrap-ansi normalizes each text it is given, once: the characters that went through it.
  const normalize = vi.spyOn(String.prototype, 'normalize')
  draft[4000] += '!'
  const value = draft.join('\n')
  composerViewport(value, { cursor: value.length }, COLS, 40)
  cursorLayout(value, value.length, COLS)
  const rewrapped = normalize.mock.contexts.map(String)
  normalize.mockRestore()

  expect(rewrapped).toEqual([draft[4000]])
})

it('places the cursor where wrapping the whole draft at once puts it', () => {
  const lines = [
    '日本語のテキストを折り返す行です。長い行',
    '\tindented\twith tabs and more words',
    'combining x\u0302 marks in a line that wraps',
    '👩‍👩‍👧 family 👍🏽 and flags 🇫🇷 in one line',
    'x'.repeat(60),
    'ends with a carriage return\r',
    ''
  ]

  // The second round edits lines the first one left in the cache.
  for (const edit of ['', '日', 'x']) {
    const value = lines.map(line => line + edit).join('\n')

    for (let end = 0; end <= value.length; end++) {
      const text = value.slice(0, end)
      const rows = wrapAnsi(text, COLS, { hard: true, trim: false }).split('\n').length

      expect(cursorLayout(text, end, COLS).line).toBe(rows - 1)
    }
  }
})
