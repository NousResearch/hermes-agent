import { describe, expect, it } from 'vitest'

import { markdownPreviewText } from './markdown-plain'

describe('markdownPreviewText', () => {
  it.each([
    ['**Dana Lee** emailed about "Contract signature needed by **5pm** today."', 'Dana Lee emailed about "Contract signature needed by 5pm today."'],
    ['## Daily brief\n\n- *Release* is out\n- see [notes](https://example.com) and `v2.1`', 'Daily brief Release is out see notes and v2.1'],
    ['> quoted __bold__ and ~~gone~~', 'quoted bold and gone'],
    ['1. first\n2) second', 'first second']
  ])('%s', (markdown, plain) => {
    expect(markdownPreviewText(markdown)).toBe(plain)
  })

  it('keeps stars and underscores that are not emphasis', () => {
    expect(markdownPreviewText('2 * 3 = 6, file_name_here, a*b')).toBe('2 * 3 = 6, file_name_here, a*b')
  })
})
