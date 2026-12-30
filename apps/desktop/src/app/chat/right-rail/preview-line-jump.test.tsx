import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { $previewTabs, closeRightRail, openPreview } from '@/store/preview'
import { prunePreviewDrafts } from '@/store/preview-edit'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const text = (rows: number) => Array.from({ length: rows }, (_, row) => `# row ${row + 1}`).join('\n') + '\n'

const FILES: Record<string, string> = {
  '/w/big.py': text(3000),
  '/w/big.py:7': text(3000),
  '/w/notes.md': text(900),
  '/w/page.html': text(900)
}

// Stands in for Electron: the file with that exact name wins, else the one the line link names.
async function normalizePreviewTarget(raw: string) {
  const named = raw.replace(/^file:\/\//, '')
  const path = FILES[named] ? named : named.replace(/(?::\d+(?:[:-]\d+)?|#L\d+(?:-L\d+)?)$/, '')
  const previewKind = path.endsWith('.html') ? 'html' : 'text'

  return { kind: 'file', label: path, path, previewKind, source: raw, url: `file://${path}` }
}

const realRect = Element.prototype.getBoundingClientRect
const rangeRects = Object.getOwnPropertyDescriptor(Range.prototype, 'getClientRects')

beforeEach(() => {
  vi.stubGlobal('hermesDesktop', {
    normalizePreviewTarget,
    readFileText: async (path: string) => ({
      binary: false,
      language: path.endsWith('.md') ? 'markdown' : 'text',
      path,
      text: FILES[path],
      truncated: false
    })
  })

  // jsdom has no layout: line N sits at 20px * (N - 1), less what its pane is scrolled by.
  Element.prototype.getBoundingClientRect = function (this: Element) {
    const line = Number(this.getAttribute('data-source-line'))

    return line ? new DOMRect(0, (line - 1) * 20 - this.closest('[data-preview-body]')!.scrollTop, 36, 20) : new DOMRect()
  }
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
})

afterEach(() => {
  cleanup()
  closeRightRail()
  prunePreviewDrafts(new Set())
  $connection.set(null)
  vi.unstubAllGlobals()
  Element.prototype.getBoundingClientRect = realRect

  if (rangeRects) {
    Object.defineProperty(Range.prototype, 'getClientRects', rangeRects)
  } else {
    Reflect.deleteProperty(Range.prototype, 'getClientRects')
  }
})

const click = async (link: string) => {
  const target = (await normalizeOrLocalPreviewTarget(link))!
  act(() => openPreview(target))
}

const tab = () => $previewTabs.get().at(-1)!
const show = (reloadKey = 0) => <LocalFilePreview reloadKey={reloadKey} tabId={tab().id} target={tab().target} />
let root: HTMLElement

const mount = () => {
  const view = render(show())
  root = view.container

  return view
}

const body = () => root.querySelector<HTMLElement>('[data-preview-body]')!

const selected = () =>
  [...root.querySelectorAll('[data-line-selected]')].map(cell => Number(cell.getAttribute('data-source-line')))

const landsOn = (...lines: number[]) =>
  waitFor(() => {
    expect(selected()).toEqual(lines)
    expect(body().scrollTop).toBeCloseTo((lines[0] - 1) * 20, 0)
  })

const settle = () => act(() => new Promise(resolve => setTimeout(resolve, 400)))

it.each([
  ['/w/big.py:2500', [2500]],
  ['/w/big.py:2500:7', [2500]],
  ['/w/big.py#L2500', [2500]],
  ['file:///w/big.py#L2500', [2500]],
  ['/w/big.py#L2500-L2502', [2500, 2501, 2502]],
  ['/w/big.py:99999', [3000]],
  ['/w/notes.md:700', [700]]
])('%s opens there with the lines highlighted', async (link, lines) => {
  await click(link)
  mount()
  await landsOn(...lines)

  // One request, not part of the tab: nothing about the line is saved with it.
  expect(JSON.stringify(tab())).not.toContain('"line"')
})

it('moves for a second link and again for the same link, and leaves the reader alone in between', async () => {
  await click('/w/big.py:2500')
  const view = mount()
  await landsOn(2500)
  await settle()

  await click('/w/big.py:40')
  view.rerender(show())
  await landsOn(40)
  expect($previewTabs.get()).toHaveLength(1)
  await settle()

  // The reader scrolls away; a reload of the file must not pull them back.
  body().scrollTop = 9000
  fireEvent.scroll(body())
  view.rerender(show(1))
  await settle()
  expect(body().scrollTop).not.toBeCloseTo(39 * 20, 0)

  await click('/w/big.py:40')
  view.rerender(show(1))
  await landsOn(40)
})

it('a reload before the reader has moved stays on the line', async () => {
  await click('/w/big.py:2500')
  const view = mount()
  await landsOn(2500)
  view.rerender(show(1))
  await settle()
  await landsOn(2500)
})

it('shows Markdown and HTML as source for a line, and rendered for a plain link', async () => {
  await click('/w/notes.md')
  const view = mount()
  await screen.findByRole('heading', { name: 'row 1' })

  await click('/w/notes.md#L700')
  view.rerender(show())
  await landsOn(700)

  await click('/w/notes.md')
  view.rerender(show())
  await screen.findByRole('heading', { name: 'row 1' })

  await click('/w/page.html:3')
  expect(tab().target.renderMode).toBe('source')
  await click('/w/page.html')
  expect(tab().target.renderMode).toBe('preview')
})

it('keeps an unsaved draft and moves the cursor of its editor', async () => {
  await click('/w/big.py')
  const view = mount()
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const editor = () => EditorView.findFromDOM(view.container.querySelector('.cm-content')!)!
  act(() => editor().dispatch({ changes: { from: 0, insert: 'my edit ' } }))

  await click('/w/big.py:2500')
  view.rerender(show())

  const { doc, selection } = editor().state
  expect(doc.line(1).text).toBe('my edit # row 1')
  expect(doc.lineAt(selection.main.head).number).toBe(2500)
})

it('a file whose own name ends like a line opens as that file', async () => {
  await click('/w/big.py:7')
  mount()
  await waitFor(() => expect(body()).not.toBeNull())
  await settle()
  expect(tab().target.path).toBe('/w/big.py:7')
  expect(selected()).toEqual([])
})
