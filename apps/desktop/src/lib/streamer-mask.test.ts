// @vitest-environment jsdom
import { act, cleanup, render } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, expect, test, vi } from 'vitest'

import { maskPrivateText, privateTextSpans } from './browser-client-log-redaction'
import { startStreamerMask } from './streamer-mask'

const KEY = ['sk', 'or', 'v1', '0123456789abcdef0123'].join('-')
const hidden = (text: string) => privateTextSpans(text).map(([start, end]) => text.slice(start, end))
let stop: (() => void) | undefined

afterEach(() => {
  stop?.()
  cleanup()
  document.body.replaceChildren()
  vi.unstubAllGlobals()
})

test('private text is found inside prose and ordinary text is left alone', () => {
  expect(hidden(`Signed in as ada@example.com with ${KEY}, not bob@example.org.`)).toEqual([
    'ada@example.com',
    'bob@example.org',
    KEY
  ])
  expect(maskPrivateText('(1) Invoice ada@example.com – Hermes')).toBe(`(1) Invoice ${'•'.repeat(15)} – Hermes`)
  expect(hidden('EXA_API_KEY="0f8fad5b-d9cb-469f"')).toEqual(['0f8fad5b-d9cb-469f'])
  expect(hidden('API key: configured. Used 12,400 tokens: 3 calls, git@github.com:org/repo, user@1000.service.')).toEqual([])
})

test('a value on its own line is masked whichever element makes the line', () => {
  // jsdom has no CSS highlights; a set of ranges is all the mask reads and writes.
  vi.stubGlobal('Highlight', class extends Set<Range> {})
  vi.stubGlobal('CSS', { highlights: new Map<string, Set<Range>>() })
  document.body.innerHTML =
    `<div>use this key<br>${KEY}</div>` +
    '<pre><span data-find-row="0">+ada@example.com</span><span data-find-row="1">+LOG_LEVEL=info</span></pre>' +
    '<div class="cm-content"><div class="cm-line">-----BEGIN PRIVATE KEY-----</div><div class="cm-line">MIIEvQ</div></div>'
  stop = startStreamerMask()

  const masked = [...CSS.highlights.get('hermes-streamer-mask')!].map(String)
  expect(masked).toEqual([KEY, '+ada@example.com', '-----BEGIN PRIVATE KEY-----MIIEvQ'])
})

test('a field that comes to hold a key is masked, and turning the mode off clears every mark', async () => {
  document.body.innerHTML = '<div><input value="plain"></div>'
  stop = startStreamerMask()
  const field = document.querySelector('input')!
  expect(field.hasAttribute('data-streamer-match')).toBe(false)

  field.value = KEY
  field.dispatchEvent(new Event('input', { bubbles: true }))
  expect(field.hasAttribute('data-streamer-match')).toBe(true)

  stop()
  expect(document.documentElement.hasAttribute('data-streamer-mode')).toBe(false)
})

test('text React changes later is masked, next to a progress bar that ticks in the same update', async () => {
  vi.stubGlobal('Highlight', class extends Set<Range> {})
  vi.stubGlobal('CSS', { highlights: new Map<string, Set<Range>>() })

  const view = (value: number, text: string) =>
    createElement(
      'div',
      null,
      createElement('progress', { max: 10, value }),
      createElement('p', null, text),
      createElement('textarea', { readOnly: true, value: text })
    )

  const { container, rerender } = render(view(1, 'plain'))
  stop = startStreamerMask()

  await act(async () => rerender(view(2, 'Write to ada@example.com')))

  expect([...CSS.highlights.get('hermes-streamer-mask')!].map(String)).toContain('ada@example.com')
  expect(container.querySelector('textarea')!.hasAttribute('data-streamer-match')).toBe(true)
})
