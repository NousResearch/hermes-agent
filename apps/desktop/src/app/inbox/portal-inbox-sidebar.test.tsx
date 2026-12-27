// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { I18nProvider } from '@/i18n'
import * as Gateway from '@/store/gateway'
import { _resetInboxForTests, type InboxItem, refreshInbox } from '@/store/inbox'
import { $notifications } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $cronRunReadOnlyVerdicts, isCronRunReadOnly } from '@/store/read-only-transcript'
import {
  $connection,
  $gatewayState,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  _resetSessionOwnerHintsForTests,
  getSessionOwnerHints,
  setSessionOwnerHint
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionTiles } from '@/store/session-states'
import { providePortalPresentation } from '@/store/shell-presentation'
import { stubMenuDomApis } from '@/test/jsdom'

import { PortalSidebar } from '../chat/sidebar/portal/portal-sidebar'
import { CRON_ROUTE, INBOX_ROUTE } from '../routes'

import { $inboxLayout, _resetInboxLayoutForTests, openInboxSidebar, setInboxLayout } from './inbox-layout'

/** The Inbox opened from the rail with the sidebar layout preferred. */
function openSidebarLayout() {
  setInboxLayout('sidebar')
  openInboxSidebar()
}

vi.mock('@/store/gateway', async importActual => {
  const actual = await importActual<typeof Gateway>()

  return {
    ...actual,
    requestGatewayForAgent: vi.fn(actual.requestGatewayForAgent)
  }
})
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  refreshProjectTree: vi.fn(async () => undefined),
  scanAndRecordRepos: vi.fn(async () => undefined)
}))
vi.mock('@/plugins/hermes-bots/roster-actions', () => ({
  openRosterBot: vi.fn(async () => true)
}))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({
  CreateGroupChatDialog: () => null
}))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

const now = Date.now() / 1000

const CHATS = [0, 1].map(
  i =>
    ({
      connection_id: 'local',
      id: `chat-${i}`,
      last_active: now - i * 60,
      message_count: 2,
      profile: 'default',
      source: 'desktop',
      started_at: now - i * 60 - 30,
      title: `Chat ${i}`
    }) as unknown as SessionInfo
)

const result = (id: string, over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: Math.floor(now) - 120,
  job_id: `job-${id}`,
  job_name: `Job ${id}`,
  preview: `result ${id}`,
  running: false,
  session_id: id,
  unread: true,
  ...over
})

const realRequest = vi.mocked(Gateway.requestGatewayForAgent).getMockImplementation()!
let listCalls = 0

function serveInbox(items: InboxItem[]) {
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (connectionId, profile, method, params) => {
    if (method === 'inbox.list') {
      listCalls += 1

      return {
        items,
        unread_count: items.filter(item => item.unread).length
      } as never
    }

    if (method === 'inbox.read') {
      return {} as never
    }

    return realRequest(connectionId, profile, method, params)
  })
}

const inboxReads = () =>
  vi
    .mocked(Gateway.requestGatewayForAgent)
    .mock.calls.filter(call => call[2] === 'inbox.read')
    .map(call => call[3]?.session_id)

function Where() {
  return <output aria-label="path">{useLocation().pathname}</output>
}

const noop = () => undefined

async function mount(items: InboxItem[]) {
  serveInbox(items)
  await act(async () => refreshInbox())

  const view = render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={['/chat-0']}>
        <I18nProvider configClient={null} initialLocale="en">
          <StableNavigateProvider>
            <RootTooltipProvider>
              <SidebarProvider>
                <PortalSidebar
                  currentView="chat"
                  onArchiveSession={noop}
                  onBranchSession={noop}
                  onDeleteSession={noop}
                  onLoadMoreSessions={noop}
                  onManageCronJob={noop}
                  onNavigate={noop}
                  onNewSessionInWorkspace={noop}
                  onNewSessionSplit={noop}
                  onResumeSession={noop}
                  onRetrySessions={noop}
                  onTriggerCronJob={async () => undefined}
                />
                <Where />
              </SidebarProvider>
            </RootTooltipProvider>
          </StableNavigateProvider>
        </I18nProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
  await act(async () => {})

  return view
}

const sessionRows = () => globalThis.document.querySelectorAll('.portal-session-row')
const resultList = () => screen.getByRole('list', { name: 'Inbox results' })
const resultRows = () => within(resultList()).getAllByRole('button')
const row = (name: string) => within(resultList()).getByRole('button', { name: new RegExp(name) })
const path = () => screen.getByLabelText('path').textContent

beforeEach(() => {
  stubMenuDomApis()
  providePortalPresentation(atom(true))
  localStorage.clear()
  _resetInboxLayoutForTests()
  $cronRunReadOnlyVerdicts.set(new Map())
  $gatewayState.set('open')
  $connection.set({ connectionId: 'local' } as never)
  $activeGatewayProfile.set('default')
  $sessions.set(CHATS)
  $selectedStoredSessionId.set(null)
  listCalls = 0
})

afterEach(() => {
  cleanup()
  providePortalPresentation(atom(false))
  _resetInboxForTests()
  $notifications.set([])
  $sessions.set([])
  $sessionTiles.set([])
  $sessionResumeRequest.set(null)
  _resetSessionOwnerHintsForTests({ storage: true })
  $selectedStoredSessionId.set(null)
  $connection.set(null)
  $gatewayState.set('idle')
  vi.mocked(Gateway.requestGatewayForAgent).mockReset()
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(realRequest)
})

it('keeps the chat list at startup, with the sidebar layout preferred by default', async () => {
  await mount([result('a')])

  expect($inboxLayout.get()).toBe('sidebar')
  expect(sessionRows()).toHaveLength(CHATS.length)
  expect(screen.queryByRole('list', { name: 'Inbox results' })).toBeNull()
})

it('shows Inbox results in place of chats and opens one into its chat with a single click', async () => {
  openSidebarLayout()
  await mount([result('a'), result('b', { unread: false })])

  expect(sessionRows()).toHaveLength(0)
  expect(resultRows()).toHaveLength(2)
  expect(within(resultList()).getAllByRole('status', { name: 'Unread' })).toHaveLength(1)

  await act(async () => fireEvent.click(row('Job a')))

  // The same door as the Inbox table: a finished run opens writable and is marked read.
  expect(inboxReads()).toEqual(['a'])
  expect(isCronRunReadOnly('a')).toBe(false)
  expect(path()).toBe('/a')
  // The list stays in the sidebar, beside the chat it opened, with the opened result selected.
  expect(row('Job a').getAttribute('aria-current')).toBe('true')
  expect(within(resultList()).queryAllByRole('status', { name: 'Unread' })).toHaveLength(0)
  expect(sessionRows()).toHaveLength(0)
})

it('opens a still-running result view-only in its chat', async () => {
  openSidebarLayout()
  await mount([result('live', { running: true })])

  expect(within(row('Job live')).getByText('Running')).toBeTruthy()
  await act(async () => fireEvent.click(row('Job live')))

  expect(isCronRunReadOnly('live')).toBe(true)
  expect(path()).toBe('/live')
})

// Session ids are only unique within one profile's store: another owner's open tile may share one.
it.each<[string, SessionOwnerRoute]>([
  ['profile', { connectionId: 'local', profile: 'work' }],
  ['connection', { connectionId: 'remote', profile: 'default' }]
])('refuses a result whose id is open as another %s’s chat, with no side effects', async (_, other) => {
  $sessionTiles.set([{ ownerRoute: other, storedSessionId: 'b' }])
  setSessionOwnerHint('b', other)
  openSidebarLayout()
  await mount([result('b')])
  const focusBefore = $focusedStoredSessionId.get()

  await act(async () => fireEvent.click(row('Job b')))

  expect($notifications.get().map(n => n.title)).toContain("Couldn't open this chat")
  expect(inboxReads()).toEqual([])
  expect(within(row('Job b')).getByRole('status', { name: 'Unread' })).toBeTruthy()
  expect($sessionResumeRequest.get()).toBeNull()
  expect(getSessionOwnerHints('b')).toEqual([other])
  expect($cronRunReadOnlyVerdicts.get().has('b')).toBe(false)
  expect($focusedStoredSessionId.get()).toBe(focusBefore)
  expect(path()).toBe('/chat-0')
  expect(row('Job b').getAttribute('aria-current')).toBeNull()
})

it.each<[string, SessionOwnerRoute]>([
  ['profile', { connectionId: 'local', profile: 'work' }],
  ['connection', { connectionId: 'remote', profile: 'default' }]
])('keeps the previous result selected beside its chat when another %s’s chat refuses the next', async (_, other) => {
  $sessionTiles.set([{ ownerRoute: other, storedSessionId: 'b' }])
  setSessionOwnerHint('b', other)
  openSidebarLayout()
  await mount([result('a', { unread: false }), result('b')])

  await act(async () => fireEvent.click(row('Job a')))
  expect(path()).toBe('/a')
  const resumeBefore = $sessionResumeRequest.get()

  await act(async () => fireEvent.click(row('Job b')))

  expect($notifications.get().map(n => n.title)).toContain("Couldn't open this chat")
  // The chat that stays open is still the one the list shows selected.
  expect(path()).toBe('/a')
  expect($sessionResumeRequest.get()).toBe(resumeBefore)
  expect(row('Job a').getAttribute('aria-current')).toBe('true')
  expect(row('Job b').getAttribute('aria-current')).toBeNull()
  expect(inboxReads()).toEqual([])
})

it('opens a result on its own profile and connection, finished writable or running view-only', async () => {
  const own = { connectionId: 'local', profile: 'default', targetProfile: 'default' }
  $sessionTiles.set([{ ownerRoute: own, storedSessionId: 'a' }])
  openSidebarLayout()
  await mount([result('a'), result('live', { running: true, unread: false })])

  await act(async () => fireEvent.click(row('Job a')))
  expect($sessionResumeRequest.get()).toMatchObject({ ownerRoute: own, sessionId: 'a' })
  expect(inboxReads()).toEqual(['a'])
  expect(isCronRunReadOnly('a')).toBe(false)

  await act(async () => fireEvent.click(row('Job live')))
  expect($sessionResumeRequest.get()).toMatchObject({ ownerRoute: own, sessionId: 'live' })
  expect(isCronRunReadOnly('live')).toBe(true)
  expect(inboxReads()).toEqual(['a'])
  expect(path()).toBe('/live')
})

it('searches, narrows to unread, marks opened results read and refreshes from the sidebar', async () => {
  openSidebarLayout()
  await mount([
    result('a', { job_name: 'Morning Release Watch' }),
    result('b', {
      job_name: 'Nightly CI Digest',
      preview: 'gateway suites passed'
    }),
    result('c', { unread: false })
  ])

  fireEvent.change(screen.getByRole('searchbox', { name: 'Search results' }), {
    target: { value: 'GATEWAY' }
  })
  expect(resultRows().map(el => el.textContent)).toEqual([expect.stringContaining('Nightly CI Digest')])
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search results' }), {
    target: { value: 'no such job' }
  })
  expect(screen.getByText('No results match your search.')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Clear search' }))
  expect(resultRows()).toHaveLength(3)

  fireEvent.click(screen.getByRole('button', { name: 'Unread only', pressed: false }))
  expect(resultRows()).toHaveLength(2)

  await act(async () => fireEvent.click(row('Morning Release Watch')))
  await act(async () => fireEvent.click(row('Nightly CI Digest')))
  expect(inboxReads()).toEqual(['a', 'b'])
  expect(screen.getByText('No unread results.')).toBeTruthy()

  const before = listCalls
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Refresh' })))
  expect(listCalls).toBe(before + 1)
})

it('says when there are no results and points at Routines', async () => {
  openSidebarLayout()
  await mount([])

  expect(screen.getByText('No results yet')).toBeTruthy()
  expect(sessionRows()).toHaveLength(0)
  fireEvent.click(screen.getByRole('button', { name: 'Routines' }))
  expect(path()).toBe(CRON_ROUTE)
})

it('goes back to Chats in place keeping the sidebar layout, or to the Inbox table', async () => {
  openSidebarLayout()
  await mount([result('a')])

  fireEvent.click(screen.getByRole('button', { name: 'Back to chats' }))
  expect(sessionRows()).toHaveLength(CHATS.length)
  expect(screen.queryByRole('list', { name: 'Inbox results' })).toBeNull()
  expect(path()).toBe('/chat-0')
  expect($inboxLayout.get()).toBe('sidebar')

  // Reopening the Inbox shows the preferred sidebar layout again, straight away.
  act(() => openInboxSidebar())
  expect(resultRows()).toHaveLength(1)
  expect(sessionRows()).toHaveLength(0)

  fireEvent.click(screen.getByRole('button', { name: 'Open Inbox table' }))
  expect(path()).toBe(INBOX_ROUTE)
  expect($inboxLayout.get()).toBe('table')
  expect(sessionRows()).toHaveLength(CHATS.length)
})

it('comes back to the same selection, search and list scroll after a remount', async () => {
  openSidebarLayout()
  const first = await mount([result('a'), result('b'), result('c', { job_name: 'Other' })])

  await act(async () => fireEvent.click(row('Job b')))
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search results' }), {
    target: { value: 'job' }
  })
  resultList().scrollTop = 80
  fireEvent.scroll(resultList())
  first.unmount()

  await mount([result('a'), result('b'), result('c', { job_name: 'Other' })])
  expect(
    (
      screen.getByRole('searchbox', {
        name: 'Search results'
      }) as HTMLInputElement
    ).value
  ).toBe('job')
  expect(resultRows()).toHaveLength(2)
  expect(row('Job b').getAttribute('aria-current')).toBe('true')
  expect(resultList().scrollTop).toBe(80)
})

/** Select `b`, search, narrow to unread and scroll: a reader position one scope must not hand on. */
async function leaveReaderPosition() {
  await act(async () => fireEvent.click(row('Job b')))
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search results' }), {
    target: { value: 'job' }
  })
  fireEvent.click(screen.getByRole('button', { name: 'Unread only', pressed: false }))
  resultList().scrollTop = 80
  fireEvent.scroll(resultList())
}

function expectFreshReaderPosition() {
  expect((screen.getByRole('searchbox', { name: 'Search results' }) as HTMLInputElement).value).toBe('')
  expect(screen.getByRole('button', { name: 'Unread only', pressed: false })).toBeTruthy()
  expect(resultRows()).toHaveLength(2)
  // Session ids are only unique within one profile's store, so the same id here is another run.
  expect(within(resultList()).queryByRole('button', { current: true })).toBeNull()
  expect(resultList().scrollTop).toBe(0)
}

// The other profile's results reuse session id `b`, and one of them is read.
const OTHER_SCOPE = [result('b', { job_name: 'Work digest' }), result('w', { job_name: 'Work sync', unread: false })]

it('starts a switched-to profile at a fresh reader position, even when the list was unmounted', async () => {
  openSidebarLayout()
  const first = await mount([result('a'), result('b')])

  await leaveReaderPosition()
  first.unmount()

  act(() => $activeGatewayProfile.set('work'))
  await mount(OTHER_SCOPE)

  expectFreshReaderPosition()
  expect($inboxLayout.get()).toBe('sidebar')
})

it('starts a switched-to gateway connection at a fresh reader position while the list is showing', async () => {
  openSidebarLayout()
  await mount([result('a'), result('b')])

  await leaveReaderPosition()

  serveInbox(OTHER_SCOPE)
  await act(async () => {
    $connection.set({ connectionId: 'remote' } as never)
    await refreshInbox()
  })

  expectFreshReaderPosition()
  expect($inboxLayout.get()).toBe('sidebar')
})
