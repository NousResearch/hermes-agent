// @vitest-environment jsdom
// The redesign's narrow window, where the right panel's tools show only in a sheet (HADESK-785).
import '@/store/session-states'

import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/app/chat/right-rail/preview', () => ({ PreviewTilePane: () => null }))

import { watchPreviewTiles } from '@/app/chat/preview-tile'
import { type HoldableGuest, watchPreviewPageUse } from '@/app/chat/right-rail/preview-page-hold'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import { NarrowOverlays } from '@/components/pane-shell/tree/renderer/narrow-overlays'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { $layoutTree, $narrowViewport, declareDefaultTree, watchContributedPanes } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $rightRailActiveTabId } from '@/store/layout'
import { openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { revealDesktopPaneForSession } from '@/store/pane-focus'
import { $previewTabs, newBrowserTab, openPreview, toggleBrowserTab } from '@/store/preview'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { usePreviewRouting } from '../session/hooks/use-preview-routing'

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

it('opens no sheet for an agent, and gives its URL a tab of its own when the page out of view holds typed text', async () => {
  act(() => openPreview(page('form')))
  await waitFor(() => expect(sheet()).toBe(pane(0)))
  act(() => toggleBrowserTab())

  const guest = Object.assign(globalThis.document.createElement('div'), { executeJavaScript: async () => true }) as HoldableGuest
  stops.push(watchPreviewPageUse(guest, $previewTabs.get()[0]!.id))

  await agentOpens('news')

  expect(sheet()).toBeNull()
  expect(urls().map(url => new URL(url).host)).toEqual(['form.test', 'news.test'])
})

it('leaves the message box in view when an agent focuses a side pane', () => {
  act(() => revealDesktopPaneForSession('files', null, true))

  expect(sheet()).toBeNull()
  expect($narrowOverlayPaneIds.get().size).toBe(0)
  expect(screen.queryByRole('tab')).toBeNull()
})
