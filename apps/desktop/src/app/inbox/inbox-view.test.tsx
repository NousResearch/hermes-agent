import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import * as Gateway from '@/store/gateway'
import { $inboxItems, $inboxLoaded } from '@/store/inbox'
import { providePortalPresentation } from '@/store/shell-presentation'
import { $shellChoice } from '@/store/shell-variant'

import { CRON_ROUTE } from '../routes'

import { InboxView } from './index'

const { InboxChatGoneError, openInboxMessage } = vi.hoisted(() => ({
  InboxChatGoneError: class InboxChatGoneError extends Error {},
  openInboxMessage: vi.fn(async (): Promise<null | string> => 'bot-chat-2')
}))

vi.mock('./open-message', () => ({ InboxChatGoneError, openInboxMessage }))

// The gateway answers `inbox.list` with nothing filed by default; individual tests may override.
vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<typeof Gateway>()),
  requestGatewayForAgent: vi.fn(async () => ({ items: [], unread_count: 0 }))
}))

afterEach(() => {
  cleanup()
  providePortalPresentation(atom(false))
  $shellChoice.set(null)
  $inboxItems.set([])
  $inboxLoaded.set(false)
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({ items: [], unread_count: 0 })
})

function Where() {
  return <output aria-label="path">{useLocation().pathname}</output>
}

async function renderInbox(redesign: boolean) {
  // The shell leaf drives wording; $shellChoice drives which page (and DOM) the component renders.
  providePortalPresentation(atom(redesign))
  $shellChoice.set(redesign)
  render(
    <MemoryRouter initialEntries={['/inbox']}>
      <I18nProvider configClient={null} initialLocale="en">
        <InboxView />
        <Where />
      </I18nProvider>
    </MemoryRouter>
  )
  await act(async () => {})
}

it('says which routine results land here and where to check the rest', async () => {
  await renderInbox(true)

  expect(screen.getByRole('heading', { level: 1, name: 'Inbox' })).toBeTruthy()
  expect(screen.getByText('No results yet')).toBeTruthy()
  expect(
    screen.getByText(
      "Messages from Hermes and your agents, and results your routines send here. Check a routine's delivery settings and recent runs in Routines."
    )
  ).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Routines' }))
  expect(screen.getByLabelText('path').textContent).toBe(CRON_ROUTE)
})

it('gives the classic shell the same correction in its own words', async () => {
  await renderInbox(false)

  expect(screen.queryByRole('heading', { level: 1 })).toBeNull()
  expect(
    screen.getByText(
      "Messages from Hermes and your bots, and results your scheduled jobs send here. Check a job's delivery settings and recent runs in Scheduled jobs."
    )
  ).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Scheduled jobs' })).toBeTruthy()
})

it('renders each inbox item on the shared card surface with unread status and preview', async () => {
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValueOnce({
    items: [
      {
        delivered_at: 1_800_000_000,
        job_id: 'job-1',
        job_name: 'Morning Release Watch',
        preview: 'Checked release assets and open PRs.',
        running: false,
        session_id: 'run-1',
        unread: true
      },
      {
        delivered_at: 1_799_990_000,
        job_id: 'job-2',
        job_name: 'Nightly CI Digest',
        preview: 'Desktop and gateway suites passed.',
        running: true,
        session_id: 'run-2',
        unread: false
      }
    ],
    unread_count: 1
  })

  await renderInbox(true)

  const rows = screen.getAllByRole('button').filter(el => el.getAttribute('data-slot') === 'row-button')
  expect(rows).toHaveLength(2)
  for (const row of rows) {
    expect(row.className).toContain('bg-(--ui-bg-card)')
    expect(row.className).toContain('rounded-(--portal-radius-settings-card,var(--radius-xl))')
  }

  expect(screen.getByRole('status', { name: 'Unread' })).toBeTruthy()
  expect(screen.getByText('Morning Release Watch')).toBeTruthy()
  expect(screen.getByText('Checked release assets and open PRs.')).toBeTruthy()
  expect(screen.getByText('Running')).toBeTruthy()
})

it('lists a message with its sender, headline, source and why it mattered, and opens that chat at it', async () => {
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) =>
    method === 'inbox.list'
      ? {
          items: [
            {
              chat_title: 'Bot Chat',
              delivered_at: 1_800_000_000,
              headline: 'Dana needs your signature by 5pm',
              job_id: '',
              job_name: 'Dana needs your signature by 5pm',
              kind: 'message',
              message_id: 42,
              preview: 'Dana needs your signature by 5pm',
              reason: 'Dana asks for a signature by 5pm',
              record_id: 'r1',
              running: false,
              session_id: 'bot-chat-2',
              source: 'Watching gmail',
              unread: true
            }
          ],
          unread_count: 1
        }
      : { record_id: 'r1', session_id: 'bot-chat-2', unread: false }
  )
  await renderInbox(true)

  expect(screen.getByText('Hermes')).toBeTruthy()
  expect(screen.getByText('Dana needs your signature by 5pm')).toBeTruthy()
  expect(screen.getByText('Watching gmail')).toBeTruthy()
  expect(screen.getByText('Dana asks for a signature by 5pm')).toBeTruthy()
  expect(screen.getByRole('status', { name: 'Unread' })).toBeTruthy()

  fireEvent.click(screen.getByText('Dana needs your signature by 5pm'))
  await act(async () => {})

  expect(openInboxMessage).toHaveBeenCalledWith(
    expect.objectContaining({ message_id: 42, record_id: 'r1' }),
    expect.anything()
  )
  const reads = vi.mocked(Gateway.requestGatewayForAgent).mock.calls.filter(call => call[2] === 'inbox.read')
  expect(reads.map(call => [call[1], call[3]])).toEqual([
    ['default', { kind: 'message', read: true, record_id: 'r1', session_id: 'bot-chat-2' }]
  ])
  expect(screen.queryByRole('status', { name: 'Unread' })).toBeNull()
})

it('says the message is gone when its saved chat was deleted, opening nothing, and reads the row', async () => {
  const { $notifications } = await import('@/store/notifications')
  $notifications.set([])
  vi.mocked(Gateway.requestGatewayForAgent).mockClear()
  openInboxMessage.mockRejectedValueOnce(new InboxChatGoneError('deleted'))
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) =>
    method === 'inbox.list'
      ? {
          items: [
            {
              chat_title: 'Bot Chat',
              delivered_at: 1_800_000_000,
              headline: 'Sam left a voicemail',
              job_id: '',
              job_name: 'Sam left a voicemail',
              kind: 'message',
              message_id: 42,
              preview: 'Sam left a voicemail',
              record_id: 'r-gone',
              running: false,
              session_id: 'deleted',
              source: 'Watching gmail',
              unread: true
            }
          ],
          unread_count: 1
        }
      : { record_id: 'r-gone', session_id: 'deleted', unread: false }
  )
  await renderInbox(true)

  fireEvent.click(screen.getByText('Sam left a voicemail'))
  await act(async () => {})

  const shown = $notifications.get().map(n => [n.kind, n.message])
  expect(shown).toContainEqual([
    'info',
    'That message is no longer in the chat. It may have been deleted or summarized.'
  ])
  expect(shown.filter(([kind]) => kind === 'error')).toEqual([]) // not "Couldn't open that chat"
  // No chat will ever show it again, so the row is read (else its badge would stick forever).
  const reads = vi.mocked(Gateway.requestGatewayForAgent).mock.calls.filter(call => call[2] === 'inbox.read')
  expect(reads.map(call => [call[1], call[3]])).toEqual([
    ['default', { kind: 'message', read: true, record_id: 'r-gone', session_id: 'deleted' }]
  ])
  expect(screen.queryByRole('status', { name: 'Unread' })).toBeNull()
})

it('keeps a message unread and says the open failed when its chat could not be opened', async () => {
  const { $notifications } = await import('@/store/notifications')
  $notifications.set([])
  vi.mocked(Gateway.requestGatewayForAgent).mockClear()
  openInboxMessage.mockRejectedValueOnce(new Error('session not found'))
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) =>
    method === 'inbox.list'
      ? {
          items: [
            {
              chat_title: 'Bot Chat',
              delivered_at: 1_800_000_000,
              headline: 'Lee shared a doc',
              job_id: '',
              job_name: 'Lee shared a doc',
              kind: 'message',
              message_id: 42,
              preview: 'Lee shared a doc',
              record_id: 'r-failed',
              running: false,
              session_id: 'deleted',
              source: 'Watching gmail',
              unread: true
            }
          ],
          unread_count: 1
        }
      : {}
  )
  await renderInbox(true)

  fireEvent.click(screen.getByText('Lee shared a doc'))
  await act(async () => {})

  expect($notifications.get().map(n => [n.kind, n.title ?? n.message])).toContainEqual([
    'error',
    "Couldn't open that chat"
  ])
  expect(vi.mocked(Gateway.requestGatewayForAgent).mock.calls.filter(call => call[2] === 'inbox.read')).toEqual([])
  expect(screen.getByRole('status', { name: 'Unread' })).toBeTruthy()
})
