// @vitest-environment jsdom
/** Keys on a focused file preview, through the app's one shortcut dispatcher. */
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { onComposerFocusRequest } from '@/app/chat/composer/focus'
import { useKeybinds } from '@/app/hooks/use-keybinds'
import { SplitVisibleContext } from '@/components/pane-shell/pane-visibility'
import { $activeTreeGroup } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { KEYBINDS_AREA } from '@/lib/keybinds/actions'
import { prunePreviewDrafts } from '@/store/preview-edit'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'

vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() }) }))

let typed: string[] = []
let stop = () => {}

beforeEach(() => {
  typed = []
  stop = onComposerFocusRequest(({ typeChar }) => void (typeChar && typed.push(typeChar)))
  vi.stubGlobal('hermesDesktop', {
    readFileText: async (path: string) => ({ binary: false, path, text: 'a = 1', truncated: false })
  })
  // jsdom ranges have no layout; the editor asks for it on focus.
  Object.defineProperties(Range.prototype, {
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() },
    getClientRects: { configurable: true, value: () => [] }
  })
})

afterEach(() => {
  stop()
  cleanup()
  prunePreviewDrafts(new Set())
  $connection.set(null)
  vi.unstubAllGlobals()
  // Test files share one page: a stub left here cannot be replaced by the next file.
  Reflect.deleteProperty(Range.prototype, 'getBoundingClientRect')
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

function Shortcuts() {
  useKeybinds({
    archiveSelectedSession: vi.fn(),
    openNewSessionTab: vi.fn(),
    requestGateway: vi.fn(),
    startFreshSession: vi.fn(),
    toggleCommandCenter: vi.fn(),
    toggleSelectedPin: vi.fn()
  })

  return null
}

function Preview({ hidden = false, path }: { hidden?: boolean; path: string }) {
  return (
    <div data-preview-pane="" data-testid={path} data-tree-group={path} {...(hidden ? { 'data-pane-hidden': '' } : {})}>
      <LocalFilePreview
        reloadKey={0}
        tabId={`file:${path}`}
        target={{ kind: 'file', label: path, path, previewKind: 'text', source: path, url: `file://${path}` }}
      />
    </div>
  )
}

const editorIn = (path: string) => screen.getByTestId(path).querySelector('.cm-editor')
const press = (init: KeyboardEventInit) =>
  fireEvent.keyDown(window.document.activeElement ?? window.document.body, init)
const CTRL_E = { code: 'KeyE', ctrlKey: true, key: 'e' }

it('Ctrl+E edits the preview on screen, and only when no text field has focus', async () => {
  render(
    <MemoryRouter>
      <Shortcuts />
      <input aria-label="message" />
      <Preview hidden path="/w/background.py" />
      <Preview path="/w/front.py" />
    </MemoryRouter>
  )
  await vi.waitFor(() => expect(screen.getAllByText('Edit')).toHaveLength(2))

  screen.getByLabelText('message').focus()
  press(CTRL_E)
  expect(editorIn('/w/front.py')).toBeNull()

  screen.getByTestId('/w/front.py').querySelector<HTMLElement>('[data-preview-body]')!.focus()
  press({ code: 'KeyE', key: 'e' })
  expect(typed).toEqual(['e'])
  expect(editorIn('/w/front.py')).toBeNull()

  press(CTRL_E)
  expect(editorIn('/w/front.py')).not.toBeNull()
  expect(editorIn('/w/background.py')).toBeNull()
})

it('Ctrl+E in a text field goes on to the next action on that key', async () => {
  const run = vi.fn()
  const off = registry.register({
    area: KEYBINDS_AREA,
    data: { defaults: ['mod+e'], id: 'demo.run', label: 'Demo', run },
    id: 'demo.run'
  })

  render(
    <MemoryRouter>
      <Shortcuts />
      <textarea aria-label="message" />
    </MemoryRouter>
  )
  screen.getByLabelText('message').focus()
  press(CTRL_E)
  off()

  expect(run).toHaveBeenCalledOnce()
})

it('Ctrl+E leaves a preview behind a full page alone', async () => {
  const page = (covered: boolean) => (
    <MemoryRouter>
      <Shortcuts />
      <SplitVisibleContext.Provider value={!covered}>
        <Preview path="/w/front.py" />
      </SplitVisibleContext.Provider>
    </MemoryRouter>
  )

  const { rerender } = render(page(true))
  await screen.findByText('Edit')
  press(CTRL_E)
  expect(editorIn('/w/front.py')).toBeNull()

  rerender(page(false))
  press(CTRL_E)
  expect(editorIn('/w/front.py')).not.toBeNull()
})

it('with two previews, Ctrl+E edits the last used one from the chat, and never another than the focused one', async () => {
  render(
    <MemoryRouter>
      <Shortcuts />
      <Preview path="/w/one.py" />
      <Preview path="/w/two.py" />
      <div data-preview-pane="">
        <button type="button">Preview anyway</button>
      </div>
    </MemoryRouter>
  )
  await vi.waitFor(() => expect(screen.getAllByText('Edit')).toHaveLength(2))

  const body = screen.getByTestId('/w/two.py').querySelector<HTMLElement>('[data-preview-body]')!
  act(() => body.focus())

  // A file that cannot be edited has the focus.
  act(() => screen.getByText('Preview anyway').focus())
  press(CTRL_E)
  expect(window.document.querySelector('.cm-editor')).toBeNull()

  act(() => {
    ;(window.document.activeElement as HTMLElement).blur()
    $activeTreeGroup.set('chat')
  })
  press(CTRL_E)
  expect(editorIn('/w/one.py')).toBeNull()
  expect(editorIn('/w/two.py')).not.toBeNull()
})

it('PageDown, PageUp, Home and End scroll the focused preview', async () => {
  render(
    <MemoryRouter>
      <Shortcuts />
      <Preview path="/w/front.py" />
    </MemoryRouter>
  )
  await screen.findByText('Edit')

  const body = screen.getByTestId('/w/front.py').querySelector<HTMLElement>('[data-preview-body]')!
  Object.defineProperties(body, { clientHeight: { value: 400 }, scrollHeight: { value: 2000 } })
  act(() => body.focus())

  const positions = ['PageDown', 'PageDown', 'PageUp', 'End', 'Home'].map(key => {
    press({ code: key, key })

    return body.scrollTop
  })

  const [first, second, third, last, home] = positions
  expect(first).toBeGreaterThan(0)
  // A page never skips lines the reader has not seen.
  expect(first).toBeLessThan(400)
  expect([second, third]).toEqual([first * 2, first])
  expect(last).toBeGreaterThanOrEqual(1600)
  expect(home).toBe(0)
})
