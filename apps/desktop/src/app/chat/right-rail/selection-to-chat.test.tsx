// @vitest-environment jsdom
/** ⌘/Ctrl+L on a file: the newest selection is what the chat gets, from the read view and the editor. */
import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { claimFloatingComposer, registerFloatingComposer } from '@/app/chat/composer/floating-target'
import {
  onComposerAttachTextRequest,
  onComposerFocusRequest,
  onComposerInsertRefsRequest,
  onComposerInsertRequest
} from '@/app/chat/composer/focus'
import { handleComposerFocusChord } from '@/app/chat/composer/focus-chord'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $previewTabs } from '@/store/preview'
import { prunePreviewDrafts, setPreviewDraft } from '@/store/preview-edit'
import { $connection, $currentCwd, $sessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { LocalFilePreview, SourceView } from './preview-file'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const CODE = 'one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\n'

let refs: unknown[] = []
let inserts: string[] = []
let stops: Array<() => void> = []

beforeEach(() => {
  refs = []
  inserts = []
  stops = [
    onComposerInsertRefsRequest(detail => void refs.push(...detail.refs)),
    onComposerInsertRequest(detail => void inserts.push(detail.text))
  ]
  // jsdom ranges have no layout; the editor asks for it on focus.
  Object.defineProperties(Range.prototype, {
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() },
    getClientRects: { configurable: true, value: () => [] }
  })
})

afterEach(() => {
  stops.forEach(stop => stop())
  window.getSelection()?.removeAllRanges()
  cleanup()
  prunePreviewDrafts(new Set())
  $connection.set(null)
  $previewTabs.set([])
  $sessionTiles.set([])
  $sessions.set([])
  $layoutTree.set(null)
  $currentCwd.set('')
  vi.unstubAllGlobals()
  // Test files share one page: a stub left here cannot be replaced by the next file.
  Reflect.deleteProperty(Range.prototype, 'getBoundingClientRect')
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

async function pressComposerChord() {
  fireEvent.keyDown(window.document.activeElement ?? window.document.body, { code: 'KeyL', ctrlKey: true, key: 'l' })
  // The composer bus delivers on the next task.
  await act(async () => new Promise(done => setTimeout(done, 0)))
}

/** Select from (line, column) to (line, column), 1-based lines, in the read view's one code block. */
function selectText(from: [number, number], to: [number, number]) {
  const node = window.document.querySelector('[data-find-row-start] pre')!.firstChild!
  const lines = node.textContent!.split('\n')
  const at = ([line, column]: [number, number]) =>
    lines.slice(0, line - 1).join('\n').length + (line > 1 ? 1 : 0) + column
  act(() => {
    window.getSelection()!.setBaseAndExtent(node, at(from), node, at(to))
    window.document.dispatchEvent(new Event('selectionchange'))
  })
}

it('sends the newer of the clicked line numbers and the selected text', async () => {
  render(<SourceView filePath="/w/ref.py" language="python" text={CODE} />)
  const number = (line: number) => screen.getByText(String(line))
  const highlighted = () => window.document.querySelectorAll('[class*="bg-amber"]').length

  fireEvent.click(number(5))
  fireEvent.click(number(8), { shiftKey: true })
  expect(highlighted()).toBe(4)

  selectText([2, 1], [5, 2])
  expect(highlighted()).toBe(0)
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/ref.py:2-5'])

  // Ending at column 0 of a line leaves that line out.
  selectText([2, 0], [4, 0])
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/ref.py:2-3'])

  fireEvent.click(number(7))
  await pressComposerChord()
  expect(refs).toEqual(['@line:/w/ref.py:7'])
})

it('sends a reference to saved editor text and the text itself while it is unsaved', async () => {
  vi.stubGlobal('hermesDesktop', {
    onPreviewFileChanged: () => () => {},
    readFileText: async () => ({ binary: false, path: '/w/ref.py', text: CODE, truncated: false }),
    watchPreviewFile: async () => ({ id: 'w' })
  })
  window.addEventListener('keydown', handleComposerFocusChord)
  stops.push(() => window.removeEventListener('keydown', handleComposerFocusChord))

  const { container } = render(
    <LocalFilePreview
      reloadKey={0}
      tabId="file:ref"
      target={{
        kind: 'file',
        label: 'ref.py',
        path: '/w/ref.py',
        previewKind: 'text',
        source: '/w/ref.py',
        url: 'file:///w/ref.py'
      }}
    />
  )

  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const view = EditorView.findFromDOM(container.querySelector('.cm-content')!)!
  const line = (n: number) => view.state.doc.line(n)
  await waitFor(() => expect(view.hasFocus).toBe(true))

  await pressComposerChord()
  expect([refs, inserts]).toEqual([[], []])

  act(() => view.dispatch({ selection: { anchor: line(2).from, head: line(4).from } }))
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/ref.py:2-3'])

  act(() => view.dispatch({ changes: { from: line(2).from, insert: '```js\n\tx\n' } }))
  act(() => view.dispatch({ selection: { anchor: line(2).from, head: line(4).to } }))
  await pressComposerChord()
  expect(refs).toEqual([])
  expect(inserts).toEqual(['`/w/ref.py:2-4`\n````\n```js\n\tx\ntwo\n````'])
})

it('sends to the chat that owns the preview, not to the one last typed in', async () => {
  const target = {
    kind: 'file' as const,
    label: 'ref.py',
    path: '/w/ref.py',
    previewKind: 'text' as const,
    source: '/w/ref.py',
    url: 'file:///w/ref.py'
  }
  const chats = ['chat-a', 'chat-b']
  const got: string[] = []

  vi.stubGlobal('hermesDesktop', {
    onPreviewFileChanged: () => () => {},
    readFileText: async () => ({ binary: false, path: '/w/ref.py', text: CODE, truncated: false }),
    watchPreviewFile: async () => ({ id: 'w' })
  })
  stops.push(
    ...chats.map(id =>
      registry.register({ area: 'panes', data: { placement: 'main' }, id: `session-tile:${id}`, render: () => null })
    )
  )
  $sessions.set([{ cwd: '/w', id: 'chat-a' } as SessionInfo])
  $currentCwd.set('/elsewhere')
  $sessionTiles.set(chats.map(storedSessionId => ({ storedSessionId })))
  $layoutTree.set(
    split(
      'row',
      chats.map(id => group([`session-tile:${id}`], { id }))
    )
  )
  $previewTabs.set([{ id: 'file:ref', sessionId: 'chat-a', target }])
  stops.push(
    ...chats.map(id => registerFloatingComposer(id, { groupId: id, target: `tile:${id}` })),
    onComposerInsertRefsRequest(detail => void got.push(`${detail.target} ${detail.refs.join()}`)),
    onComposerInsertRequest(detail => void got.push(`${detail.target} ${detail.text}`)),
    onComposerFocusRequest(detail => void got.push(`focus ${detail.target}`))
  )

  // Loaded and listening for the shortcut before anything is pressed: the Edit button shows a moment earlier.
  const { container } = await act(async () =>
    render(
      <>
        {chats.map(id => (
          <div data-composer-surface-id={id} data-composer-target={`tile:${id}`} key={id} />
        ))}
        <LocalFilePreview reloadKey={0} tabId="file:ref" target={target} />
      </>
    )
  )

  await screen.findByRole('button', { name: 'Edit' })
  claimFloatingComposer('chat-b')
  selectText([2, 1], [5, 2])
  await pressComposerChord()
  expect(got.splice(0)).toEqual(['tile:chat-a @line:ref.py:2-5', 'focus tile:chat-a'])

  // A pinned preview belongs to every chat: it goes where the user is.
  act(() => $previewTabs.set([{ id: 'file:ref', pinned: true, sessionId: 'chat-a', target }]))
  claimFloatingComposer('chat-b')
  await pressComposerChord()
  expect(got.splice(0)).toEqual(['tile:chat-b @line:/w/ref.py:2-5', 'focus tile:chat-b'])
  act(() => $previewTabs.set([{ id: 'file:ref', sessionId: 'chat-a', target }]))

  fireEvent.click(screen.getByRole('button', { name: 'Edit' }))
  const view = EditorView.findFromDOM(container.querySelector('.cm-content')!)!
  await waitFor(() => expect(view.hasFocus).toBe(true))
  act(() => view.dispatch({ selection: { anchor: 0, head: 3 } }))
  claimFloatingComposer('chat-b')
  await pressComposerChord()
  expect(got.splice(0)).toEqual(['tile:chat-a @line:ref.py:1', 'focus tile:chat-a'])

  act(() => view.dispatch({ changes: { from: 0, insert: 'x' }, selection: { anchor: 0, head: 4 } }))
  claimFloatingComposer('chat-b')
  await pressComposerChord()
  expect(got).toEqual(['tile:chat-a `ref.py:1`\n```\nxone\n```', 'focus tile:chat-a'])
})

const REF_TARGET = {
  kind: 'file' as const,
  label: 'ref.py',
  path: '/w/ref.py',
  previewKind: 'text' as const,
  source: '/w/ref.py',
  url: 'file:///w/ref.py'
}

const stubFile = (text: string, bridge: object = {}) =>
  vi.stubGlobal('hermesDesktop', {
    onPreviewFileChanged: () => () => {},
    readFileText: async () => ({ binary: false, path: '/w/ref.py', text, truncated: false }),
    watchPreviewFile: async () => ({ id: 'w' }),
    ...bridge
  })

async function openEditor(container: HTMLElement) {
  if (!container.querySelector('.cm-content')) {
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  }

  const view = EditorView.findFromDOM(container.querySelector('.cm-content')!)!
  act(() => view.focus())
  await waitFor(() => expect(view.hasFocus).toBe(true))

  return view
}

it('sends unsaved code holding an @ as an attachment, which no reference parser reads', async () => {
  const code = '@app.get("/health")\n@property\n@file:x\n@diff\n'
  const attached: string[] = []
  stubFile('')
  stops.push(
    onComposerAttachTextRequest(detail => {
      detail.handled = true
      attached.push(detail.text)
    })
  )

  const { container } = render(<LocalFilePreview reloadKey={0} tabId="file:ref" target={REF_TARGET} />)
  const view = await openEditor(container)
  act(() => view.dispatch({ changes: { from: 0, insert: code }, selection: { anchor: 0, head: code.length } }))
  await pressComposerChord()

  expect(attached).toEqual([`\`/w/ref.py:1-4\`\n\`\`\`\n${code}\`\`\``])
  expect([refs, inserts]).toEqual([[], []])
})

it('sends the newest selection when several places on screen have one', async () => {
  render(
    <>
      <p>transcript</p>
      <div data-testid="a">
        <SourceView filePath="/w/a.py" language="python" text={CODE} />
      </div>
      <div data-testid="b">
        <SourceView filePath="/w/b.py" language="python" text={CODE} />
      </div>
    </>
  )

  const number = (file: string, line: number) => within(screen.getByTestId(file)).getByText(String(line))
  const focusBody = (file: string) =>
    act(() => screen.getByTestId(file).querySelector<HTMLElement>('[data-preview-body]')!.focus())

  // Text in A, then a number clicked in B.
  focusBody('a')
  selectText([2, 0], [3, 2])
  fireEvent.click(number('b', 5))
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/b.py:5'])

  // Text in A, then a Shift-click in B, which leaves the browser's focus where it was.
  focusBody('a')
  selectText([2, 0], [3, 2])
  fireEvent.click(number('b', 6), { shiftKey: true })
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/b.py:6'])

  // Numbers clicked in both.
  fireEvent.click(number('a', 4))
  fireEvent.click(number('b', 7))
  act(() => (window.document.activeElement as HTMLElement).blur())
  await pressComposerChord()
  expect(refs.splice(0)).toEqual(['@line:/w/b.py:7'])

  // Text selected outside every file: no file answers with its older lines.
  act(() => {
    window.getSelection()!.selectAllChildren(screen.getByText('transcript'))
    window.document.dispatchEvent(new Event('selectionchange'))
  })
  await pressComposerChord()
  expect(refs).toEqual([])
})

it.each([
  ['the file has no watch', { watchPreviewFile: undefined }, CODE],
  ['a restored draft is older than the file', {}, `new first line\n${CODE}`]
])('sends the text itself when %s', async (_, bridge, disk) => {
  stubFile(disk, bridge)

  // Typed in, then undone: nothing unsaved is left to say the text may differ.
  if (disk !== CODE) {
    setPreviewDraft('file:ref', { baseline: CODE, draft: `x${CODE}`, scope: '' })
  }

  const { container } = render(<LocalFilePreview reloadKey={0} tabId="file:ref" target={REF_TARGET} />)
  const view = await openEditor(container)

  if (disk !== CODE) {
    act(() => view.dispatch({ changes: { from: 0, to: 1 } }))
  }

  act(() => view.dispatch({ selection: { anchor: 0, head: 3 } }))
  await pressComposerChord()

  expect(refs).toEqual([])
  expect(inserts).toEqual(['`/w/ref.py:1`\n```\none\n```'])
})

it('sends a line reference again after a save that keeps the editor open', async () => {
  let disk = CODE
  stubFile(CODE, {
    readFileText: async () => ({ binary: false, path: '/w/ref.py', text: disk, truncated: false }),
    writeTextFile: async (path: string, text: string) => {
      disk = text

      return { path }
    }
  })
  const { container } = render(<LocalFilePreview reloadKey={0} tabId="file:ref" target={REF_TARGET} />)
  const view = await openEditor(container)
  act(() => view.dispatch({ changes: { from: 0, insert: 'x' }, selection: { anchor: 0, head: 4 } }))
  fireEvent.keyDown(view.contentDOM, { ctrlKey: true, key: 's' })
  await waitFor(() => expect(disk).toBe(`x${CODE}`))
  await waitFor(() => expect(screen.getByRole('button', { name: 'Done' })).toBeTruthy())
  await pressComposerChord()

  expect(inserts).toEqual([])
  expect(refs).toEqual(['@line:/w/ref.py:1'])
})
