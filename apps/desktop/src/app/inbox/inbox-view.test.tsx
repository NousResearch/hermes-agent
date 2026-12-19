import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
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
      "This Inbox shows results that this agent's routines send here. Check a routine's delivery settings and recent runs in Routines."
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
      "This Inbox shows results that this profile's scheduled jobs send here. Check a job's delivery settings and recent runs in Scheduled jobs."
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

function issued(hoursAgo: number): number {
  return Math.floor(Date.now() / 1000) - hoursAgo * 3600
}

function runItem(id: string, deliveredAt: number, extra: object = {}) {
  return {
    delivered_at: deliveredAt,
    job_id: `job-${id}`,
    job_name: `Briefing ${id}`,
    preview: `Issued text ${id}`,
    running: false,
    session_id: id,
    unread: false,
    ...extra
  }
}

it('retires a result issued before local midnight from Today and offers keeping only there', async () => {
  vi.useFakeTimers({ now: new Date(2026, 11, 17, 9, 0, 0), shouldAdvanceTime: true })

  try {
    vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValueOnce({
      items: [
        runItem('fresh', issued(1)),
        // Yesterday 23:00 local: an unsaved card that must leave Today; its saved chat survives.
        runItem('stale', issued(10)),
        runItem('stale-saved', issued(11), { kept: { save: 'chat-saved' } })
      ],
      unread_count: 0
    })

    await renderInbox(true)

    const today = screen.getByRole('region', { name: 'Today' })
    const earlier = screen.getByRole('region', { name: 'Earlier' })
    expect(today.textContent).toContain('Briefing fresh')
    expect(today.textContent).not.toContain('Briefing stale')
    expect(earlier.textContent).toContain('Briefing stale')
    expect(within(today).getByRole('button', { name: 'Save as chat' })).toBeTruthy()
    expect(within(earlier).queryByRole('button', { name: 'Save as chat' })).toBeNull()
    expect(within(earlier).getAllByRole('button', { name: 'Open saved chat' })).toHaveLength(1)
  } finally {
    vi.useRealTimers()
  }
})

it('makes one follow-up chat per result and reopens it instead of forking a second', async () => {
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_c, _p, method) =>
    method === 'inbox.keep'
      ? { chat_id: 'chat-follow', created: true, kind: 'follow_up', session_id: 'fresh' }
      : { items: [runItem('fresh', issued(0))], unread_count: 0 }
  )

  await renderInbox(true)
  fireEvent.click(screen.getByRole('button', { name: 'Ask follow-up' }))
  await act(async () => {})
  fireEvent.click(screen.getByRole('button', { name: 'Open follow-up' }))
  await act(async () => {})

  const keeps = vi.mocked(Gateway.requestGatewayForAgent).mock.calls.filter(call => call[2] === 'inbox.keep')
  expect(keeps.map(call => call[3])).toEqual([{ kind: 'follow_up', session_id: 'fresh' }])
  expect(screen.getByLabelText('path').textContent).toContain('chat-follow')
})
