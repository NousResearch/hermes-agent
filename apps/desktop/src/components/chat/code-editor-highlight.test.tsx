import { EditorView } from '@codemirror/view'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { shikiLanguageForFilename } from '@/lib/markdown-code'

import { CodeEditor } from './code-editor'
import { highlightDualTokens } from './highlight-engine'
import { SOURCE_VIEW_THEME } from './shiki-config'

// jsdom has no text layout, and CodeMirror measures on the first frame it gets.
beforeEach(() => {
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
})

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

function openEditor(filePath: string, initialValue: string) {
  const { container } = render(
    <CodeEditor filePath={filePath} initialValue={initialValue} onChange={() => undefined} />
  )

  return EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!
}

const colorOf = (view: EditorView, text: string) =>
  [...view.dom.querySelectorAll<HTMLElement>('.cm-line span')].find(span => span.textContent?.trim() === text)?.style
    .color

function readColorOf(code: string, language: string, text: string) {
  const tokens = highlightDualTokens(code, language, SOURCE_VIEW_THEME).tokens.flat()
  // Through a style, so both sides are written the same way.
  const { color } = tokens.find(token => token.content.trim() === text)!.htmlStyle!

  return render(<span style={{ color }} />).container.querySelector('span')!.style.color
}

it.each([
  ['Makefile', 'all: b\n\techo hi # 😀 note', '# 😀 note', 'all', '#'],
  ['main.tf', 'count = 1 # note', '# note', '=', '#'],
  ['a.zig', 'const a = 1; // note', '// note', 'const', '//'],
  ['tsconfig.jsonc', '{"a": 1 // note\n}', '// note', '1', '//']
])('edits %s in the colors it is read in', async (filePath, code, note, word, comment) => {
  const language = shikiLanguageForFilename(filePath)
  const view = openEditor(filePath, code)

  const noteColor = readColorOf(code, language, note)

  await waitFor(() => expect(colorOf(view, note)).toBe(noteColor), { timeout: 10_000 })
  expect(colorOf(view, word)).toBe(readColorOf(code, language, word))
  expect(view.state.languageDataAt('commentTokens', 0)).toEqual([{ line: comment }])

  // New text keeps the old colors in place at once, then gets its own.
  act(() => view.dispatch({ changes: { from: 0, insert: `${comment} new\n` } }))
  expect(colorOf(view, note)).toBe(noteColor)
  await waitFor(() => expect(colorOf(view, `${comment} new`)).toBe(noteColor))
})

it.each([
  ['.env', 'A=1 # note'],
  ['.bashrc', 'export A=1 # note'],
  ['page.mdx', '# note'],
  ['server.conf', 'a = 1 # note']
])('colors %s by the language it is read in', async (filePath, code) => {
  const view = openEditor(filePath, code)

  await waitFor(() => expect(view.dom.querySelector('.cm-line span')).toBeTruthy(), { timeout: 10_000 })
})
