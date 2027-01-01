// @vitest-environment jsdom
// The redesign's narrow window, where the right panel's tools show only in a sheet (HADESK-785).
import '@/store/session-states'

import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/app/chat/right-rail/preview', () => ({ PreviewTilePane: () => null }))

import { watchPreviewTiles } from '@/app/chat/preview-tile'
import { togglePaneReveal, withoutPaneOverlays } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { findGroupOfPane, group, type LayoutNode, setGroupMinimized, split } from '@/components/pane-shell/tree/model'
import { NarrowOverlays, narrowOverlayWidth } from '@/components/pane-shell/tree/renderer/narrow-overlays'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import {
  $collapsedTreeSides,
  $layoutTree,
  $narrowViewport,
  declareDefaultTree,
  setTreePaneHidden,
  setTreeSideCollapsed,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { localPreviewTarget } from '@/lib/local-preview'
import { $rightRailActiveTabId } from '@/store/layout'
import { openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { revealDesktopPaneForSession } from '@/store/pane-focus'
import { $previewTabs, closeRightRailTab, newBrowserTab, openPreview, toggleBrowserTab } from '@/store/preview'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { usePreviewRouting } from '../session/hooks/use-preview-routing'

import { $overviewPaneVisible, toggleOverviewPane } from './developer-tool-panel'
import { usePortalZoneHeader } from './portal-conversation-header'
import { PortalPanelAddToolMenu } from './portal-tab-overflow'

const stops: (() => void)[] = []
const page = (name: string) => ({ kind: 'url', label: name, source: `https://${name}.test`, url: `https://${name}.test` }) as const
const urls = () => $previewTabs.get().map(tab => tab.target.url)
const sheet = () => globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay]')?.dataset.narrowOverlay ?? null
const tab = (id: string) => globalThis.document.querySelector<HTMLElement>(`[data-narrow-overlay-tab="${id}"]`)!
const pane = (index: number) => `preview-tile:${$previewTabs.get()[index]!.id}`

/** The saved layout without which tab is in front of a zone, or the pages the test itself opened. */
const zones = (node: LayoutNode | null = $layoutTree.get()): unknown =>
  node?.type === 'split'
    ? { children: node.children.map(zones), id: node.id, weights: node.weights }
    : { id: node?.id, minimized: node?.minimized, panes: node?.panes.filter(id => !id.startsWith('preview-tile:')) }

let gatewayEvent: (event: GatewayEvent) => void = () => undefined

function App() {
  gatewayEvent = usePreviewRouting({ baseHandleGatewayEvent: vi.fn(), currentCwd: '/work', requestGateway: vi.fn() }).handleDesktopGatewayEvent

  return (
    <>
      <div data-testid="docked-row">
        <PortalPanelAddToolMenu groupId="none" shownPanes={[]} />
      </div>
      <NarrowOverlays />
    </>
  )
}

/** The agent of the chat in front calls open_preview. */
const agentOpens = (name: string) =>
  act(async () => {
    gatewayEvent({ payload: { url: page(name).url }, session_id: 'runtime-a', type: 'preview.open' } as unknown as GatewayEvent)
    await new Promise(resolve => setTimeout(resolve, 30))
  })

beforeAll(() => {
  stubMenuDomApis()
  stubResizeObserver()
  provideZoneHeader(usePortalZoneHeader)
  watchPreviewTiles()
})

beforeEach(() => {
  vi.stubGlobal('matchMedia', () => ({ addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() }))
  $shellChoice.set(true)

  for (const [id, placement] of [['sessions', 'left'], ['workspace', 'main'], [OVERVIEW_PANE_ID, 'right'], ['files', 'right'], ['review', 'right']] as const) {
    stops.push(
      registry.register({ area: 'panes', data: { collapsible: placement !== 'main', placement }, id, render: () => null, title: id })
    )
  }

  // Each tool in a zone of its own, as Default ships it, with a divider the user has dragged.
  declareDefaultTree(
    split(
      'row',
      [group(['sessions']), group(['workspace']), group([OVERVIEW_PANE_ID]), split('column', [group(['files']), group(['review'])], [1, 2.4])],
      [1, 3.17, 1, 1.4]
    )
  )
  stops.push(watchContributedPanes() ?? (() => undefined))
  $narrowViewport.set(true)
  $activeSessionId.set('runtime-a')
  $selectedStoredSessionId.set('chat-a')
  openOverviewPane()
  render(
    <MemoryRouter>
      <App />
    </MemoryRouter>
  )
})

afterEach(() => {
  cleanup()
  $previewTabs.set([])
  stops.splice(0).forEach(stop => stop())
  ;['files', 'review', OVERVIEW_PANE_ID].forEach(id => setTreePaneHidden(id, false))
  $narrowViewport.set(false)
  $layoutTree.set(null)
})

afterAll(() => {
  $shellChoice.set(null)
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  vi.unstubAllGlobals()
})

it('shows what the user opens, with a "+" and every open tab of the side, and leaves the layout alone', async () => {
  const saved = zones()

  fireEvent.keyDown(screen.getByTestId('docked-row').querySelector('button')!, { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: /Files/ }))
  expect(sheet()).toBe('files')
  expect(tab(OVERVIEW_PANE_ID)).not.toBeNull()
  expect(tab('review')).not.toBeNull()
  expect(globalThis.document.querySelector('[data-narrow-overlay] :is([data-slot=portal-panel-add-tool],[data-slot=portal-panel-new-tab])')).not.toBeNull()

  act(() => toggleBrowserTab())
  expect(sheet()).toBe(pane(0))
  act(() => toggleBrowserTab())
  expect(sheet()).toBeNull()
  expect(zones()).toEqual(saved)
})

it.each([
  ['a press', (id: string) => fireEvent.pointerDown(tab(id), { button: 0 })],
  ['the keyboard', (id: string) => fireEvent.keyDown(tab(id), { key: 'Enter' })]
])('makes the page picked in the sheet by %s the one the shortcut and an agent act on', async (_how, pick) => {
  act(() => openPreview(page('first')))
  act(() => {
    newBrowserTab()
    openPreview(page('second'))
  })
  await waitFor(() => expect(sheet()).toBe(pane(1)))

  act(() => void pick(pane(0)))
  expect($rightRailActiveTabId.get()).toBe($previewTabs.get()[0]!.id)

  await agentOpens('third')
  expect(urls().map(url => new URL(url).host)).toEqual(['third.test', 'second.test'])

  act(() => toggleBrowserTab())
  expect(sheet()).toBeNull()
})

it('keeps a linked note in its saved zone when a classic split hint reaches the sheet', async () => {
  const note = localPreviewTarget('/vault/target.md')!
  act(() => openPreview(note))
  const target = pane(0)
  await waitFor(() => expect(sheet()).toBe(target))
  const zone = findGroupOfPane($layoutTree.get()!, target)!.id
  const origin = findGroupOfPane($layoutTree.get()!, 'workspace')!.id
  expect(zone).not.toBe(origin)
  const collapsed = $collapsedTreeSides.get()

  try {
    act(() => {
      togglePaneReveal(target, 'close')
      setTreeSideCollapsed('right', true)
      $layoutTree.set(setGroupMinimized($layoutTree.get()!, zone, true))
    })
    const saved = zones()
    expect(sheet()).toBeNull()

    act(() => openPreview({ ...note }, undefined, undefined, undefined, undefined, false, origin))
    await waitFor(() => expect(sheet()).toBe(target))
    expect(findGroupOfPane($layoutTree.get()!, target)?.id).toBe(zone)
    expect($collapsedTreeSides.get().has('right')).toBe(true)
    expect(zones()).toEqual(saved)
    expect($rightRailActiveTabId.get()).toBe($previewTabs.get()[0]!.id)
  } finally {
    act(() => $collapsedTreeSides.set(collapsed))
  }
})

it('keeps a closed sheet closed for an agent, whose page is the selected one, and moves an open one to it', async () => {
  await agentOpens('news')
  expect(sheet()).toBeNull()
  expect($rightRailActiveTabId.get()).toBe($previewTabs.get()[0]!.id)

  act(() => void togglePaneReveal('files', 'open'))
  await agentOpens('weather')
  expect(urls().map(url => new URL(url).host)).toEqual(['weather.test'])
  expect(sheet()).toBe(pane(0))
})

it('goes on to a tab that is left when the one in front closes, and does not come back by itself', async () => {
  act(() => openPreview(page('news')))
  await waitFor(() => expect(sheet()).toBe(pane(0)))
  act(() => closeRightRailTab($previewTabs.get()[0]!.id))
  expect(sheet()).not.toBeNull()

  act(() => void togglePaneReveal(sheet()!, 'close'))
  await agentOpens('news')
  expect(sheet()).toBeNull()
})

it('closes with its last tab: an agent opening that tool again shows nothing, and Escape is free', () => {
  act(() => ['review', OVERVIEW_PANE_ID].forEach(id => setTreePaneHidden(id, true)))
  act(() => void togglePaneReveal('files', 'open'))
  expect(sheet()).toBe('files')

  act(() => setTreePaneHidden('files', true))
  expect(sheet()).toBeNull()
  expect(fireEvent.keyDown(globalThis.document.body, { key: 'Escape' })).toBe(true)

  act(() => withoutPaneOverlays(() => setTreePaneHidden('files', false)))
  expect(sheet()).toBeNull()
})

it('leaves the message box in view when an agent focuses a side pane', () => {
  act(() => revealDesktopPaneForSession('files', null, true))

  expect(sheet()).toBeNull()
  expect($narrowOverlayPaneIds.get().size).toBe(0)
  expect(screen.queryByRole('tab')).toBeNull()
})

// #180180: every right-side tab is in the overlay's set, so having a tab there is not being shown.
it('switches to Overview from its own button while another tool shows, and closes it on the next press', () => {
  act(() => void togglePaneReveal('files', 'open'))
  expect(sheet()).toBe('files')
  expect($overviewPaneVisible.get()).toBe(false)

  act(() => void toggleOverviewPane())
  expect(sheet()).toBe(OVERVIEW_PANE_ID)
  expect($overviewPaneVisible.get()).toBe(true)

  act(() => void toggleOverviewPane())
  expect(sheet()).toBeNull()
})

it('ends the tab row with the same tools for a zone minimized in the wide layout, which stays minimized', async () => {
  const width = () => {
    const files = registry.getArea('panes').find(item => item.id === 'files')!

    return narrowOverlayWidth({ overrides: {}, paneFor: () => files, paneGone: () => false }, $layoutTree.get(), files)
  }

  const open = width()
  $layoutTree.set(setGroupMinimized($layoutTree.get()!, findGroupOfPane($layoutTree.get()!, 'files')!.id, true))
  const saved = zones()

  // Sized as the minimized rail, all but 28px of the sheet lay outside the window.
  expect(width()).toBe(open)

  act(() => void togglePaneReveal('files', 'open'))
  expect(sheet()).toBe('files')
  expect(globalThis.document.querySelector('[data-narrow-overlay] :is([data-slot=portal-panel-add-tool],[data-slot=portal-panel-new-tab])')).not.toBeNull()

  fireEvent.pointerDown(tab('review'), { button: 0 })
  fireEvent.pointerDown(tab('files'), { button: 0 })
  expect(sheet()).toBe('files')
  expect(zones()).toEqual(saved)

  // From the menu too: opening Files restored every minimized zone of the side.
  for (const [name, id] of [[/Files/, 'files'], [/Review/, 'review']] as const) {
    fireEvent.keyDown(screen.getByTestId('docked-row').querySelector('button')!, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name }))
    expect(sheet()).toBe(id)
    expect(zones()).toEqual(saved)
  }
})

it('opens a page in the sheet from a minimized column, which stays minimized in the wide layout', () => {
  act(() => void openPreview(page('one')))
  const zone = () => findGroupOfPane($layoutTree.get()!, pane(0))!
  act(() => $layoutTree.set(setGroupMinimized($layoutTree.get()!, zone().id, true)))

  act(() => void openPreview(page('two')))

  expect(sheet()).toBe(pane(0))
  expect(zone().minimized).toBe(true)
})
