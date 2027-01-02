import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { ConfirmHost } from '@/components/confirm-host'
import { group } from '@/components/pane-shell/tree/model'
import { TreeGroup } from '@/components/pane-shell/tree/renderer/tree-group'
import { $hiddenTreePanes, $layoutTree, $narrowViewport } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $confirmRequest } from '@/store/confirm'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles, type SessionTileDelegate, setSessionTileDelegate } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'
import type { SessionInfo } from '@/types/hermes'

import { watchSessionTiles, workspaceTabActions } from './session-tile'

// The transport: the REST rename the dialog falls back to with no live runtime.
const renameSession = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<object>()), renameSession }))

const row = (id: string, title: string): SessionInfo => ({
  cwd: null,
  ended_at: null,
  id,
  input_tokens: 0,
  is_active: false,
  last_active: 1,
  message_count: 2,
  model: null,
  output_tokens: 0,
  parent_session_id: null,
  preview: null,
  source: 'desktop',
  started_at: 1,
  title,
  tool_call_count: 0
})

const panes = ['workspace', 'session-tile:s2', 'session-tile:s3']
const delegate = { archiveSession: vi.fn(async () => {}), deleteSession: vi.fn(async () => {}) }

let disposeWorkspace = () => {}

function Host() {
  const node = useStore($layoutTree)

  return (
    <MemoryRouter>
      {node?.type === 'group' && <TreeGroup node={node} />}
      <ConfirmHost />
    </MemoryRouter>
  )
}

/** Opens the phone picker, then the given tab's own menu from its row. */
function openTabMenu(title: string) {
  fireEvent.pointerDown(screen.getByRole('button', { name: /^3 tabs/ }), { button: 0, ctrlKey: false })
  fireEvent.click(screen.getByRole('menuitem', { name: `Actions for ${title}` }))
}

beforeAll(() => {
  // Real tile mirror: the tabs register with the same chrome a Webapp gets.
  $sessionTiles.set([{ storedSessionId: 's2' }, { storedSessionId: 's3' }])
  watchSessionTiles()
})

beforeEach(() => {
  // The phone tab picker belongs to the explicit classic rollback.
  $shellChoice.set(false)
  stubResizeObserver()
  stubMenuDomApis()
  vi.stubGlobal('CSS', { escape: (value: string) => value })
  vi.stubGlobal(
    'matchMedia',
    vi.fn().mockReturnValue({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })
  )
  globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
  disposeWorkspace = registry.register({
    area: 'panes',
    id: 'workspace',
    title: 'Main chat',
    // The production main-tab menu factory, gated on the selected session.
    data: { placement: 'main', tabActions: workspaceTabActions },
    render: () => <p>main chat</p>
  })
  $sessions.set([row('s1', 'Main chat'), row('s2', 'Trip plan'), row('s3', 'Old draft')])
  setSessionTileDelegate(delegate as unknown as SessionTileDelegate)
  renameSession.mockResolvedValue({ title: 'Trip plan v2' })
  $layoutTree.set({ ...group(panes), active: 'workspace', tabStrip: 'always' })
  $narrowViewport.set(true)
})

afterEach(() => {
  cleanup()
  $confirmRequest.set(null)
  $hiddenTreePanes.set(new Set())
  $shellChoice.set(null)
  disposeWorkspace()
  $layoutTree.set(null)
  $narrowViewport.set(false)
  $selectedStoredSessionId.set(null)
  delete globalThis.document.documentElement.dataset.hermesDesktopHost
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

it('archives and deletes a background tab from the phone picker, delete behind its confirm', async () => {
  render(<Host />)

  openTabMenu('Trip plan')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Archive' }))
  expect(delegate.archiveSession).toHaveBeenCalledWith('s2', expect.objectContaining({ id: 's2' }))

  openTabMenu('Old draft')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete' }))
  expect(delegate.deleteSession).not.toHaveBeenCalled()
  fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Delete' }))
  await waitFor(() => expect(delegate.deleteSession).toHaveBeenCalledWith('s3', expect.objectContaining({ id: 's3' })))

  // Neither verb touched the tab the user was on.
  expect($layoutTree.get()).toMatchObject({ active: 'workspace' })
})

it('renames a background tab from the phone picker', async () => {
  render(<Host />)

  openTabMenu('Trip plan')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Rename…' }))
  const input = await screen.findByRole('textbox')
  fireEvent.change(input, { target: { value: 'Trip plan v2' } })
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Save' })))

  expect(renameSession).toHaveBeenCalledWith('s2', 'Trip plan v2', undefined)
  await waitFor(() => expect($sessions.get().find(s => s.id === 's2')?.title).toBe('Trip plan v2'))
})

it("offers the main tab's menu only once it holds a session, and targets that session", async () => {
  render(<Host />)
  const picker = () => screen.getByRole('button', { name: /^3 tabs/, hidden: true })

  fireEvent.pointerDown(picker(), { button: 0, ctrlKey: false })
  expect(screen.queryByRole('menuitem', { name: 'Actions for Main chat' })).toBeNull()
  fireEvent.pointerDown(picker(), { button: 0, ctrlKey: false })

  act(() => $selectedStoredSessionId.set('s1'))
  openTabMenu('Main chat')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Archive' }))
  expect(delegate.archiveSession).toHaveBeenCalledWith('s1', expect.objectContaining({ id: 's1' }))
})

it('hands focus back to the picker when a tab menu closes without a dialog', async () => {
  render(<Host />)

  openTabMenu('Trip plan')
  fireEvent.keyDown((await screen.findByRole('menuitem', { name: 'Archive' })).closest('[role=menu]')!, { key: 'Escape' })

  await waitFor(() => expect(globalThis.document.activeElement).toBe(screen.getByRole('button', { name: /^3 tabs/ })))
})

it('gates Hide tab bar on the phone picker for Portal, Classic lone-shown, and Classic multi-pane', async () => {
  $selectedStoredSessionId.set('s1')
  $layoutTree.set({ ...group(panes), active: 'workspace' })

  render(<Host />)

  // Classic + 3 shown panes: offered and sets tabStrip: 'never'.
  openTabMenu('Main chat')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Hide tab bar' }))
  expect($layoutTree.get()).toMatchObject({ tabStrip: 'never' })

  // Classic + only workspace shown (siblings hidden): omitted.
  act(() => {
    $layoutTree.set({ ...group(panes), active: 'workspace' })
    $hiddenTreePanes.set(new Set(['session-tile:s2', 'session-tile:s3']))
  })
  fireEvent.pointerDown(screen.getByRole('button', { name: /^1 tab/ }), { button: 0, ctrlKey: false })
  fireEvent.click(screen.getByRole('menuitem', { name: 'Actions for Main chat' }))
  await screen.findByRole('menu')
  expect(screen.queryByRole('menuitem', { name: 'Hide tab bar' })).toBeNull()
  fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

  // Portal + 3 shown chat tabs (active workspace): omitted.
  // Flipping $shellChoice swaps modeLayout's persisted tree slot and syncs $narrowViewport.
  act(() => {
    $hiddenTreePanes.set(new Set())
    $shellChoice.set(true)
    $narrowViewport.set(true)
    $layoutTree.set({ ...group(panes), active: 'workspace' })
  })
  openTabMenu('Main chat')
  await screen.findByRole('menu')
  expect(screen.queryByRole('menuitem', { name: 'Hide tab bar' })).toBeNull()
  expect($layoutTree.get()).toMatchObject({ tabStrip: undefined })
})
