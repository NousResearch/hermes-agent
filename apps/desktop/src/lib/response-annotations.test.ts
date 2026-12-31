// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { composerPlainText, refChipHtml } from '@/app/chat/composer/rich-editor'
import { referenceRe } from '@/components/assistant-ui/reference-kinds'

import {
  captureResponseSelection,
  formatResponseAnnotations,
  onResponseAnnotationsOpen,
  openResponseAnnotations,
  parseResponseAnnotations
} from './response-annotations'

describe('response annotation references', () => {
  it('does not offer response annotations for selected user text or the main draft', () => {
    for (const markup of ['<p>A user message</p>', '<div contenteditable="true">An ordinary reply</div>']) {
      const root = document.createElement('div')
      root.innerHTML = markup
      document.body.append(root)
      const range = document.createRange()
      range.selectNodeContents(root.firstElementChild!)
      window.getSelection()!.removeAllRanges()
      window.getSelection()!.addRange(range)
      expect(captureResponseSelection()).toBeNull()
      root.remove()
    }

    window.getSelection()!.removeAllRanges()
  })
  it('keeps three pairs in one native chip and round-trips every character', () => {
    const data = {
      type: 'response-annotations' as const,
      version: 1 as const,
      label: '3 annotations',
      annotations: [
        { id: '1', text: 'First passage', comment: 'First comment' },
        { id: '2', text: '```js\n  call(`x`);\n```', comment: 'two\nlines' },
        { id: '3', text: '@file:/private/example <script> /command', comment: 'Keep this literal' }
      ]
    }

    const token = formatResponseAnnotations(data)
    const matches = [...token.matchAll(referenceRe())]
    expect(matches).toHaveLength(1)
    expect(matches[0]![1]).toBe('annotation')
    const raw = matches[0]![2]!
    expect(parseResponseAnnotations(raw.slice(1, -1))).toEqual(data)
    const editor = document.createElement('div')
    editor.innerHTML = 'Existing reply ' + refChipHtml('annotation', raw)
    expect(editor.textContent).toBe('Existing reply 3 annotations')
    expect(composerPlainText(editor).trimEnd()).toBe('Existing reply ' + token)
  })

  it('refuses invalid, non-string, unknown-version, duplicate or oversized entries rather than hiding data', () => {
    expect(parseResponseAnnotations(null as unknown as string)).toBeNull()
    expect(parseResponseAnnotations(undefined as unknown as string)).toBeNull()
    for (const value of [
      '{}',
      'not json',
      JSON.stringify({ type: 'response-annotations', version: 1, label: '1', annotations: [] }),
      JSON.stringify({
        type: 'response-annotations',
        version: 2,
        label: '1 annotation',
        annotations: [{ id: 'a', text: 'Future version', comment: '' }]
      })
    ]) {
      expect(parseResponseAnnotations(value)).toBeNull()
    }

    expect(() =>
      formatResponseAnnotations({
        type: 'response-annotations',
        version: 1,
        label: '2 annotations',
        annotations: [
          { id: 'same', text: 'one', comment: '' },
          { id: 'same', text: 'two', comment: '' }
        ]
      })
    ).toThrow()
  })
  it('round-trips 1,000 annotations as one native chip and rejects oversized batches intact', () => {
    const data = {
      type: 'response-annotations' as const,
      version: 1 as const,
      label: '1000 annotations',
      annotations: Array.from({ length: 1000 }, (_, index) => ({
        id: String(index),
        text: 'Selected passage ' + index,
        comment: 'Comment ' + index
      }))
    }
    const token = formatResponseAnnotations(data)
    const matches = [...token.matchAll(referenceRe())]
    expect(matches).toHaveLength(1)
    const raw = matches[0]![2]!
    expect(parseResponseAnnotations(raw.slice(1, -1))).toEqual(data)
    const editor = document.createElement('div')
    editor.innerHTML = refChipHtml('annotation', raw)
    expect(editor.textContent).toBe('1000 annotations')
    expect(composerPlainText(editor).trimEnd()).toBe(token)
    expect(() =>
      formatResponseAnnotations({
        ...data,
        annotations: [...data.annotations, { id: '1001', text: 'More', comment: '' }]
      })
    ).toThrow()
    expect(() =>
      formatResponseAnnotations({
        ...data,
        annotations: data.annotations.map(item => ({ ...item, comment: 'x'.repeat(600) }))
      })
    ).toThrow()
    expect(data.annotations).toHaveLength(1000)
  })

  it('reports whether an open request was claimed by a consumer so hosts can fall back when no plugin listens', () => {
    const value = JSON.stringify({
      type: 'response-annotations',
      version: 1,
      label: '1 annotation',
      annotations: [{ id: 'a', text: 'Passage', comment: 'Note' }]
    })

    // No plugin listener -> unclaimed (false).
    expect(openResponseAnnotations({ value, editable: false })).toBe(false)
    // Invalid payload -> never dispatched or claimed.
    expect(openResponseAnnotations({ value: '{}', editable: false })).toBe(false)

    // Listener explicitly declining with `false` -> unclaimed.
    const offDecline = onResponseAnnotationsOpen(() => false)

    try {
      expect(openResponseAnnotations({ value, editable: false })).toBe(false)
    } finally {
      offDecline()
    }

    // Standard consumer listener (void / Promise return) -> claimed (true).
    const received = vi.fn()
    const offClaim = onResponseAnnotationsOpen(received)

    try {
      expect(openResponseAnnotations({ value, editable: false })).toBe(true)
      expect(received).toHaveBeenCalledWith({ value, editable: false })
    } finally {
      offClaim()
    }
  })
})
