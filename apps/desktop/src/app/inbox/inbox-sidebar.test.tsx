import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import * as Gateway from '@/store/gateway'
import { _resetInboxForTests, type InboxItem } from '@/store/inbox'
import { $notifications } from '@/store/notifications'
import { $cronRunReadOnlyVerdicts, isCronRunReadOnly } from '@/store/read-only-transcript'
import { providePortalPresentation } from '@/store/shell-presentation'
import { $shellChoice } from '@/store/shell-variant'

import { CRON_ROUTE, INBOX_ROUTE, NEW_CHAT_ROUTE } from '../routes'

import { $inboxLayout, $inboxSidebarShown, _resetInboxLayoutForTests, setInboxLayout } from './inbox-layout'

import { InboxView } from './index'

vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<typeof Gateway>()),
  requestGatewayForAgent: vi.fn(async () => ({ items: [], unread_count: 0 }))
}))

beforeEach(() => {
  localStorage.clear()
  _resetInboxLayoutForTests()
  $cronRunReadOnlyVerdicts.set(new Map())
})

afterEach(() => {
  cleanup()
  providePortalPresentation(atom(false))
  $shellChoice.set(null)
  _resetInboxForTests()
  $notifications.set([])
  vi.mocked(Gateway.requestGatewayForAgent).mockReset()
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({
    items: [],
    unread_count: 0
  })
})

const listItem = (id: string, over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: 1_800_000_000,
  job_id: `job-${id}`,
  job_name: `Job ${id}`,
  preview: `result ${id}`,
  running: false,
  session_id: id,
  unread: true,
  ...over
})

function serveInbox(items: InboxItem[]) {
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_c, _p, method) =>
    method === 'inbox.read' ? {} : { items, unread_count: items.filter(entry => entry.unread).length }
  )
}

const inboxReads = () =>
  vi
    .mocked(Gateway.requestGatewayForAgent)
    .mock.calls.filter(call => call[2] === 'inbox.read')
    .map(call => call[3]?.session_id)

function Where() {
  return <output aria-label="path">{useLocation().pathname}</output>
}

async function renderInbox(redesign: boolean) {
  providePortalPresentation(atom(redesign))
  $shellChoice.set(redesign)
  const view = render(
    <MemoryRouter initialEntries={[INBOX_ROUTE]}>
      <I18nProvider configClient={null} initialLocale="en">
        <InboxView />
        <Where />
      </I18nProvider>
    </MemoryRouter>
  )
  await act(async () => {})

  return view
}

const layoutSwitch = (pressed: boolean) => screen.getByRole('button', { name: 'Sidebar layout', pressed })
const tableRows = () => globalThis.document.querySelectorAll('[data-slot="row-button"]')
const resultList = () => screen.getByRole('list', { name: 'Inbox results' })
const resultRows = () => within(resultList()).getAllByRole('button')

it('opens in the sidebar layout by default and switches to the table and back in the classic shell', async () => {
  serveInbox([listItem('a'), listItem('b', { unread: false })])
  const first = await renderInbox(false)

  expect(tableRows()).toHaveLength(0)
  expect(resultRows()).toHaveLength(2)

  fireEvent.click(layoutSwitch(true))

  expect(tableRows()).toHaveLength(2)
  expect(screen.queryByRole('list', { name: 'Inbox results' })).toBeNull()

  // The choice is this machine's preference: a fresh mount comes back to it.
  first.unmount()
  await renderInbox(false)
  expect(tableRows()).toHaveLength(2)

  fireEvent.click(layoutSwitch(false))
  expect(tableRows()).toHaveLength(0)
  expect(resultRows()).toHaveLength(2)
})

it('keeps the Portal Inbox a table and sends the results to the chat sidebar on request', async () => {
  setInboxLayout('table')
  serveInbox([listItem('a'), listItem('b', { unread: false })])
  await renderInbox(true)

  expect(tableRows()).toHaveLength(2)
  fireEvent.click(layoutSwitch(false))

  // Portal shows the results in the real chat sidebar, beside the chat stage, not a second list here.
  expect($inboxLayout.get()).toBe('sidebar')
  expect($inboxSidebarShown.get()).toBe(true)
  expect(screen.getByLabelText('path').textContent).toBe(NEW_CHAT_ROUTE)
  expect(screen.queryByRole('list', { name: 'Inbox results' })).toBeNull()
})

// The dock or sheet waits for the chat route the switch lands on; inbox-narrow.test.tsx proves both
// widths on the mounted shell, where the route settles.

it('keeps the Portal Inbox page a table even while the sidebar shows the results', async () => {
  setInboxLayout('sidebar')
  serveInbox([listItem('a')])
  await renderInbox(true)

  expect(tableRows()).toHaveLength(1)
  expect(screen.queryByRole('list', { name: 'Inbox results' })).toBeNull()
  fireEvent.click(layoutSwitch(true))
  expect($inboxLayout.get()).toBe('table')
})

async function renderSidebar(items: InboxItem[], redesign = false) {
  setInboxLayout('sidebar')
  serveInbox(items)

  return renderInbox(redesign)
}

const row = (name: string) => within(resultList()).getByRole('button', { name: new RegExp(name) })

it('reads a selected result beside the list and opens it in its real chat only on request', async () => {
  await renderSidebar([listItem('a'), listItem('b', { running: true, unread: false })])

  expect(screen.getByText('Select a result to read it.')).toBeTruthy()

  fireEvent.click(row('Job a'))

  expect(row('Job a').getAttribute('aria-current')).toBe('true')
  const pane = screen.getByRole('region', { name: 'Job a' })
  expect(within(pane).getByText('result a')).toBeTruthy()
  // Selecting is reading the preview, not opening the run: it stays unread and on the Inbox.
  expect(inboxReads()).toEqual([])
  expect(screen.getByLabelText('path').textContent).toBe(INBOX_ROUTE)

  await act(async () => fireEvent.click(within(pane).getByRole('button', { name: 'Open chat' })))

  expect(inboxReads()).toEqual(['a'])
  expect(isCronRunReadOnly('a')).toBe(false)
})

it('opens a still-running result view-only from the reading pane', async () => {
  await renderSidebar([listItem('live', { running: true, unread: false })])

  fireEvent.click(row('Job live'))
  const pane = screen.getByRole('region', { name: 'Job live' })
  expect(within(pane).getByText('Running')).toBeTruthy()
  expect(within(pane).getByText('Still running. You can watch it, and reply once it finishes.')).toBeTruthy()

  fireEvent.click(within(pane).getByRole('button', { name: 'View run' }))

  expect(isCronRunReadOnly('live')).toBe(true)
})

it('comes back to the same selection and list scroll after leaving for a chat', async () => {
  const first = await renderSidebar([listItem('a'), listItem('b'), listItem('c')])

  fireEvent.click(row('Job b'))
  const list = resultList()
  list.scrollTop = 120
  fireEvent.scroll(list)

  first.unmount()
  await renderInbox(false)

  expect(row('Job b').getAttribute('aria-current')).toBe('true')
  expect(screen.getByRole('region', { name: 'Job b' })).toBeTruthy()
  expect(resultList().scrollTop).toBe(120)
})

const search = () => screen.getByRole('searchbox', { name: 'Search results' })

it('narrows the list by search, says when nothing matches, and keeps the search after leaving', async () => {
  const first = await renderSidebar([
    listItem('a', { job_name: 'Morning Release Watch' }),
    listItem('b', {
      job_name: 'Nightly CI Digest',
      preview: 'gateway suites passed'
    })
  ])

  fireEvent.change(search(), { target: { value: 'GATEWAY' } })
  expect(resultRows().map(el => el.textContent)).toEqual([expect.stringContaining('Nightly CI Digest')])

  fireEvent.change(search(), { target: { value: 'nothing like this' } })
  expect(screen.queryByRole('list', { name: 'Inbox results' })).toBeNull()
  expect(screen.getByText('No results match your search.')).toBeTruthy()

  fireEvent.change(search(), { target: { value: 'morning' } })
  first.unmount()
  await renderInbox(false)
  expect((search() as HTMLInputElement).value).toBe('morning')
  expect(resultRows()).toHaveLength(1)

  fireEvent.change(search(), { target: { value: 'nothing like this' } })
  fireEvent.click(screen.getByRole('button', { name: 'Clear search' }))
  expect((search() as HTMLInputElement).value).toBe('')
  expect(resultRows()).toHaveLength(2)
})

it('shows only unread results on request and says when none are left', async () => {
  await renderSidebar([listItem('a'), listItem('b', { unread: false })])

  const unreadOnly = screen.getByRole('button', {
    name: 'Unread only',
    pressed: false
  })
  fireEvent.click(unreadOnly)
  expect(resultRows().map(el => el.textContent)).toEqual([expect.stringContaining('Job a')])

  // Opening the last unread result marks it read; the unread view then says it is clear.
  fireEvent.click(row('Job a'))
  const pane = screen.getByRole('region', { name: 'Job a' })
  await act(async () => fireEvent.click(within(pane).getByRole('button', { name: 'Open chat' })))
  expect(inboxReads()).toEqual(['a'])
  expect(screen.getByText('No unread results.')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Unread only', pressed: true }))
  expect(resultRows()).toHaveLength(2)
  expect(screen.queryAllByRole('status', { name: 'Unread' })).toHaveLength(0)
})

it.each([
  ['classic', false, 'Scheduled jobs'],
  ['redesign', true, 'Routines']
])('keeps the empty Inbox and its way back to the table in the %s sidebar layout', async (_name, redesign, cta) => {
  setInboxLayout('sidebar')
  serveInbox([])
  await renderInbox(redesign)

  expect(screen.getByText('No results yet')).toBeTruthy()
  fireEvent.click(layoutSwitch(true))
  fireEvent.click(screen.getByRole('button', { name: cta }))
  expect(screen.getByLabelText('path').textContent).toBe(CRON_ROUTE)
})
