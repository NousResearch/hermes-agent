// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { Link, MemoryRouter, Route, Routes, useNavigate } from 'react-router'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import {
  $collapsedTreeSides,
  $hiddenStripTabs,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  declareDefaultTree,
  noteActiveTreeGroup
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import * as Gateway from '@/store/gateway'
import { _resetInboxForTests, type InboxItem, refreshInbox } from '@/store/inbox'
import { $sidebarOpen, setSidebarOpen } from '@/store/layout'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import type * as WindowsStore from '@/store/windows'
import { stubResizeObserver } from '@/test/jsdom'

import { SimplifiedNavigationSurface } from '../contrib/simplified-navigation-surface'
import { $widthClass } from '../redesign/breakpoints'
import { ARTIFACTS_ROUTE, INBOX_ROUTE } from '../routes'

import { $inboxSidebarShown, _resetInboxLayoutForTests, openInboxSidebar, setInboxLayout } from './inbox-layout'
import { PortalInboxSidebar } from './portal-inbox-sidebar'

import { InboxView } from '.'

vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<typeof WindowsStore>()),
  isAuxiliaryWindow: () => false
}))

vi.mock('@/store/gateway', async importActual => {
  const actual = await importActual<typeof Gateway>()

  return { ...actual, requestGatewayForAgent: vi.fn(actual.requestGatewayForAgent) }
})

const realRequest = vi.mocked(Gateway.requestGatewayForAgent).getMockImplementation()!

const ITEMS: InboxItem[] = [
  {
    delivered_at: Math.floor(Date.now() / 1000) - 120,
    job_id: 'job-a',
    job_name: 'Nightly digest',
    preview: 'digest result',
    running: false,
    session_id: 'run-a',
    unread: true
  }
]

// The chat sidebar pane, as portal-sidebar.tsx:959 branches it: the Inbox results in place of the chats.
function ChatSidebarBody() {
  return useStore($inboxSidebarShown) ? <PortalInboxSidebar /> : <p>chat list</p>
}

const disposers: (() => void)[] = []

// A wide or narrow window: the media queries and the width class agree.
function stubViewport(narrow: boolean) {
  $widthClass.set(narrow ? 'medium' : 'wide')
  vi.stubGlobal(
    'matchMedia',
    vi.fn((query: string) => ({
      addEventListener: () => undefined,
      addListener: () => undefined,
      matches: narrow && query.includes('max-width'),
      media: query,
      removeEventListener: () => undefined,
      removeListener: () => undefined
    }))
  )
}

// Runs when the rail navigates, after the pick and before the route changes: a window resized then.
let beforeNavigating = () => {}

function Shell() {
  const navigate = useNavigate()

  return (
    <>
      <SimplifiedNavigationSurface
        onNavigate={item => {
          beforeNavigating()

          if (item.route) {
            void navigate(item.route)
          }
        }}
      />
      {/* The shell's real pane tree: the docked zones on a wide window, its narrow sheets otherwise. */}
      <LayoutTreeRoot />
      <Routes>
        <Route element={<p>chat stage</p>} path="/" />
        <Route element={<InboxView />} path={INBOX_ROUTE} />
        <Route element={<Link to="/">Back to the chat</Link>} path={ARTIFACTS_ROUTE} />
      </Routes>
    </>
  )
}

async function mount(route: string) {
  const view = render(
    <MemoryRouter initialEntries={[route]}>
      <I18nProvider configClient={null} initialLocale="en">
        <RootTooltipProvider>
          <Shell />
        </RootTooltipProvider>
      </I18nProvider>
    </MemoryRouter>
  )
  await act(async () => {})

  return view
}

// Clicks, then lets navigation, route-collapse layout effects, the sheet controller and the
// Inbox refresh all settle before anything is read off the screen.
async function click(element: HTMLElement) {
  await act(async () => fireEvent.click(element))
  await act(async () => {})
}

const sheet = () => window.document.querySelector<HTMLElement>('[data-narrow-overlay="sessions"]')
const railButton = (name: string) =>
  within(screen.getByRole('navigation', { name: 'Hermes' })).getByRole('button', { name })

function expectInboxResultsSheet() {
  const overlay = sheet()
  expect(overlay, 'the narrow chat sidebar sheet is on screen').not.toBeNull()
  const results = within(overlay!).getByRole('list', { name: 'Inbox results' })
  expect(within(results).getByRole('button', { name: /Nightly digest/ })).toBeTruthy()
}

beforeAll(() => {
  stubResizeObserver()
})

beforeEach(async () => {
  localStorage.clear()
  stubViewport(true)
  beforeNavigating = () => {}
  $shellChoice.set(true)
  $hiddenStripTabs.set(new Set())
  $hiddenTreePanes.set(new Set())
  $routeCollapsedPanes.set(new Set())
  noteActiveTreeGroup(null)
  _resetInboxLayoutForTests()
  $gatewayState.set('open')
  $connection.set({ connectionId: 'local' } as never)
  $activeGatewayProfile.set('default')
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (connectionId, profile, method, params) =>
    method === 'inbox.list'
      ? ({ items: ITEMS, unread_count: ITEMS.length } as never)
      : realRequest(connectionId, profile, method, params)
  )
  await act(async () => refreshInbox())

  disposers.push(
    registry.register({
      area: 'panes',
      // The core sessions pane's chrome (contrib/controller.tsx): openInboxSidebar names its alias.
      data: { collapsible: true, placement: 'left', revealAliases: ['chat-sidebar'], width: '237px' },
      id: 'sessions',
      render: () => <ChatSidebarBody />,
      title: 'sessions'
    }),
    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'workspace'
    })
  )
  declareDefaultTree(split('row', [group(['sessions']), group(['workspace'])]))
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  $layoutTree.set(null)
  $routeCollapsedPanes.set(new Set())
  $widthClass.set('wide')
  $shellChoice.set(false)
  $connection.set(null)
  $gatewayState.set('idle')
  _resetInboxForTests()
  _resetInboxLayoutForTests()
  vi.mocked(Gateway.requestGatewayForAgent).mockReset()
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(realRequest)
  vi.unstubAllGlobals()
  setSidebarOpen(true)
})

it('harness control: the Inbox rail on a chat opens the narrow sheet with the Inbox results', async () => {
  await mount('/')
  expect($narrowViewport.get()).toBe(true)
  expect(sheet()).toBeNull()

  await click(railButton('Inbox'))

  expectInboxResultsSheet()
})

it('switching the Inbox table to the sidebar layout on narrow shows the results sheet beside the chat', async () => {
  setInboxLayout('table')
  await mount(INBOX_ROUTE)
  expect($routeCollapsedPanes.get().has('sessions')).toBe(true)

  await click(screen.getByRole('button', { name: 'Sidebar layout' }))

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect($inboxSidebarShown.get()).toBe(true)
  expectInboxResultsSheet()
})

it('the Inbox rail from Library on narrow shows the results sheet beside the chat', async () => {
  await mount(ARTIFACTS_ROUTE)
  expect($routeCollapsedPanes.get().has('sessions')).toBe(true)

  await click(railButton('Inbox'))

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect($inboxSidebarShown.get()).toBe(true)
  expectInboxResultsSheet()
})

// A sheet waiting for its chat route belongs to that navigation, not the next visit: a navigation
// that lands elsewhere first, or Chats, drops it, so a later arrival on the chat never replays it.
it('drops a waiting Inbox sheet when another navigation lands first', async () => {
  setInboxLayout('table')
  await mount(INBOX_ROUTE)
  act(() => openInboxSidebar('/'))

  await click(railButton('Library'))
  await click(screen.getByRole('link', { name: 'Back to the chat' }))

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect(sheet()).toBeNull()
})

// The surface that would settle the arrival went away (the shell remounted): the remounted one
// lands on the chat route fresh, and the old wait never reveals anything. Wide, because the dock's
// reveal is a store write; a narrow sheet's reveal event would fire before the remounted overlay
// listens, so a narrow case passes whether or not the wait was dropped.
it('drops a waiting dock reveal when the shell unmounts before its chat route lands', async () => {
  stubViewport(false)
  setInboxLayout('table')
  const first = await mount(INBOX_ROUTE)
  act(() => setSidebarOpen(false))
  act(() => openInboxSidebar('/'))
  first.unmount()

  await mount('/')

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect(sheet()).toBeNull()
  expect($sidebarOpen.get(), 'the dock stays folded').toBe(false)
})

it('drops a waiting Inbox sheet when Chats is picked', async () => {
  await mount(ARTIFACTS_ROUTE)
  act(() => openInboxSidebar('/'))

  await click(railButton('Chats'))

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect($inboxSidebarShown.get()).toBe(false)
  expect(sheet()).toBeNull()
})

/** Nothing from `element` up to the document hides it: no folded track, hidden or inert ancestor. */
function expectRendered(element: HTMLElement) {
  for (let node: HTMLElement | null = element; node; node = node.parentElement) {
    const style = getComputedStyle(node)
    const hidden =
      node.hidden ||
      node.hasAttribute('inert') ||
      node.getAttribute('aria-hidden') === 'true' ||
      style.display === 'none' ||
      style.visibility === 'hidden'
    expect(hidden, `<${node.tagName.toLowerCase()} class="${node.className}"> hides the results`).toBe(false)
  }
}

// The results list the real tree docks in the chat sidebar's zone, found even when something hides it.
const dockedResults = () =>
  screen
    .queryAllByRole('list', { hidden: true, name: 'Inbox results' })
    .filter(list => list.closest('[data-tree-group]') && !list.closest('[data-narrow-overlay]'))

const expectDockOpen = () => {
  expect($sidebarOpen.get(), 'the dock preference is open').toBe(true)
  expect($collapsedTreeSides.get().has('left'), 'the dock side is unfolded').toBe(false)
  expect(sheet(), 'no narrow sheet on a wide window').toBeNull()
  const [results, ...more] = dockedResults()
  expect(results, 'the Inbox results are docked in the chat sidebar zone').toBeTruthy()
  expect(more).toHaveLength(0)
  expectRendered(results!)
  expect(within(results!).getByRole('button', { name: /Nightly digest/ })).toBeTruthy()
}

it('harness control: a folded dock keeps its results mounted but not shown', async () => {
  stubViewport(false)
  await mount('/')
  await act(async () => openInboxSidebar())
  expectDockOpen()

  act(() => setSidebarOpen(false))

  expect(dockedResults()).toHaveLength(1)
  expect(() => expectRendered(dockedResults()[0]!)).toThrow(/hides the results/)
})

it('switching the Inbox table to the sidebar layout on wide brings back the folded dock beside the chat', async () => {
  stubViewport(false)
  setInboxLayout('table')
  await mount(INBOX_ROUTE)
  act(() => setSidebarOpen(false))

  await click(screen.getByRole('button', { name: 'Sidebar layout' }))

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect($inboxSidebarShown.get()).toBe(true)
  expectDockOpen()
})

// The arrival reveals for the window the navigation lands in, not the one the Inbox was picked in.
it('a window widened on the way from Library to the chat brings back the folded dock', async () => {
  await mount(ARTIFACTS_ROUTE)
  act(() => setSidebarOpen(false))
  beforeNavigating = () => stubViewport(false)

  await click(railButton('Inbox'))

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect($narrowViewport.get()).toBe(false)
  expect($inboxSidebarShown.get()).toBe(true)
  expectDockOpen()
})

it('a window narrowed on the way from Library to the chat shows the results sheet and keeps the dock folded', async () => {
  stubViewport(false)
  await mount(ARTIFACTS_ROUTE)
  act(() => setSidebarOpen(false))
  beforeNavigating = () => stubViewport(true)

  await click(railButton('Inbox'))

  expect(screen.getByText('chat stage')).toBeTruthy()
  expect($narrowViewport.get()).toBe(true)
  expectInboxResultsSheet()
  expect($sidebarOpen.get(), 'the wide dock preference stays folded').toBe(false)
})
