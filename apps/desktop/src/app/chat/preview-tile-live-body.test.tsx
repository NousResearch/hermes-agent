import { act, cleanup, render } from '@testing-library/react'
import { createElement, useEffect } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { declareDefaultTree, treePanesWithPrefix, watchContributedPanes } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $previewTabs, newBrowserTab, openPreview } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'

import { watchPreviewTiles } from './preview-tile'

// A native guest has a lifetime beyond React: a remount, or any detach of its
// element, destroys the Electron guest (unsaved input, page JS state). Count
// both, on a stand-in for the pane body.
const disconnected: HTMLElement[] = []
const mounts = new Map<string, number>()

class LiveGuest extends HTMLElement {
  disconnectedCallback() {
    disconnected.push(this)
  }
}

if (!customElements.get('preview-live-guest')) {
  customElements.define('preview-live-guest', LiveGuest)
}

vi.mock('./right-rail/preview', () => ({
  PreviewTilePane: ({ tabId }: { tabId: string }) => {
    useEffect(() => {
      mounts.set(tabId, (mounts.get(tabId) ?? 0) + 1)
    }, [tabId])

    return createElement('preview-live-guest', { 'data-tab': tabId }, createElement('input', { defaultValue: '' }))
  }
}))

vi.mock('./right-rail/preview-console-store', () => ({
  forgetPreviewConsole: () => undefined
}))

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

beforeEach(() => {
  disconnected.length = 0
  mounts.clear()
  vi.stubGlobal('ResizeObserver', ResizeObserverStub)
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  stubMenuDomApis()
})

afterEach(() => {
  cleanup()
  $previewTabs.set([])
  $shellChoice.set(null)
  vi.unstubAllGlobals()
})

beforeAll(() => {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'grp-main' }))
  watchContributedPanes()
  watchPreviewTiles()
})

// The behaviour a user sees: switching A -> B -> A shows A's Browser with the
// page they left — the same guest, never torn down in between — and B's drawer
// does not show it. Opening sibling tabs keeps it mounted too (in Classic the
// third open gives the first tab a new dock anchor).
it.each([false, true])('keeps the live Browser across session switches and sibling tabs (Portal: %s)', portal => {
  $shellChoice.set(portal)
  $selectedStoredSessionId.set('sess-live-a')
  act(() => openPreview({ kind: 'url', label: 'A', source: 'https://a.example', url: 'https://a.example' }))
  const aTab = $previewTabs.get()[0]!.id

  const { container } = render(
    <MemoryRouter>
      <LayoutTreeRoot />
    </MemoryRouter>
  )

  const guestFor = (tabId: string) => container.querySelector<HTMLElement>(`preview-live-guest[data-tab="${tabId}"]`)

  const aGuest = guestFor(aTab)!
  const input = aGuest.querySelector('input')!
  input.value = 'unsaved in A'

  act(() => $selectedStoredSessionId.set('sess-live-b'))
  expect(treePanesWithPrefix('preview-tile:')).toEqual([])
  expect(aGuest.isConnected).toBe(true)
  expect(aGuest.closest('[inert]')).not.toBeNull()

  act(() => $selectedStoredSessionId.set('sess-live-a'))
  expect(treePanesWithPrefix('preview-tile:')).toEqual([`preview-tile:${aTab}`])
  expect(guestFor(aTab)).toBe(aGuest)
  expect(aGuest.closest('[inert]')).toBeNull()
  expect(input.value).toBe('unsaved in A')
  expect(disconnected).not.toContain(aGuest)
  expect(mounts.get(aTab)).toBe(1)

  act(newBrowserTab)
  act(newBrowserTab)

  expect(treePanesWithPrefix('preview-tile:')).toHaveLength(3)
  expect(mounts.get(aTab)).toBe(1)
  expect(disconnected).not.toContain(aGuest)
  expect(guestFor(aTab)?.querySelector('input')?.value).toBe('unsaved in A')
})

// Bots are profiles: opening another bot's chat swaps the rail onto that
// profile's bucket. The page left behind is a hidden session's page all the
// same, so coming back to the bot shows the very same guest, not a reload.
it("keeps the live Browser body when the next chat on screen belongs to another profile", async () => {
  const { setPreviewScope } = await import('@/store/preview')

  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'grp-main' }))
  watchContributedPanes()
  watchPreviewTiles()

  $selectedStoredSessionId.set('sess-bot-a')
  act(() => openPreview({ kind: 'url', label: 'A', source: 'http://localhost:4321', url: 'http://localhost:4321' }))
  const aTab = $previewTabs.get().find(tab => tab.target.source === 'http://localhost:4321')!.id

  const { container } = render(createElement(LayoutTreeRoot))
  const guestFor = (tabId: string) => container.querySelector<HTMLElement>(`preview-live-guest[data-tab="${tabId}"]`)
  const aGuest = guestFor(aTab)!

  aGuest.querySelector('input')!.value = 'typed in bot A'

  act(() => {
    setPreviewScope('bot-b')
    $selectedStoredSessionId.set('sess-bot-b')
  })
  expect(treePanesWithPrefix('preview-tile:')).not.toContain(`preview-tile:${aTab}`)
  expect(aGuest.isConnected).toBe(true)

  act(() => {
    setPreviewScope('default')
    $selectedStoredSessionId.set('sess-bot-a')
  })
  expect(guestFor(aTab)).toBe(aGuest)
  expect(aGuest.querySelector('input')!.value).toBe('typed in bot A')
  expect(disconnected).not.toContain(aGuest)
  expect(mounts.get(aTab)).toBe(1)
})

// A chat still loading has no runtime yet. The rail must already follow the
// chat picked, or the launch profile's pinned page comes up live beside it.
it("keeps the launch agent's pinned page parked while another bot's chat loads", async () => {
  const { setPreviewScope, setPreviewTabPinned } = await import('@/store/preview')
  const { $activeSessionId, setSessionOwnerHint } = await import('@/store/session')
  await import('@/store/session-states')

  setSessionOwnerHint('chat-b', { connectionId: 'local', profile: 'bot-b' })
  setSessionOwnerHint('chat-c', { connectionId: 'local', profile: 'bot-c' })
  setPreviewScope('default')
  act(() => openPreview({ kind: 'url', label: 'A', source: 'http://localhost:4322', url: 'http://localhost:4322' }))
  const pinned = $previewTabs.get().at(-1)!.id
  act(() => setPreviewTabPinned(pinned, true))

  const { container } = render(createElement(LayoutTreeRoot))
  const guest = container.querySelector<HTMLElement>(`preview-live-guest[data-tab="${pinned}"]`)!
  expect(guest.closest('[inert]')).toBeNull()

  act(() => {
    $selectedStoredSessionId.set('chat-b')
    $activeSessionId.set('runtime-b')
    setPreviewScope('bot-b')
  })
  expect(guest.closest('[inert]')).not.toBeNull()

  // The order a cold resume writes them in.
  act(() => {
    $selectedStoredSessionId.set('chat-c')
    $activeSessionId.set(null)
  })
  expect(treePanesWithPrefix('preview-tile:')).toEqual([])
  expect(guest.closest('[inert]')).not.toBeNull()
  expect(disconnected).not.toContain(guest)
})
