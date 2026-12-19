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

// The gateway answers `inbox.list` with nothing filed by default; individual tests may override.
vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<typeof Gateway>()),
  requestGatewayForAgent: vi.fn(async () => ({ items: [], unread_count: 0 }))
}))

afterEach(() => {
  cleanup()
  window.localStorage.removeItem('hermes.desktop.global.inboxSort.v1')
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

it('groups unread oldest first, switches direction and restores the choice across shells', async () => {
  // Radix scrolls the active option into view, which jsdom does not implement.
  HTMLElement.prototype.scrollIntoView ??= vi.fn()
  const items = [4, 3, 2, 1].map(n => ({
    delivered_at: 1_800_000_000 + n,
    job_id: String(n),
    job_name: `Job ${n}`,
    preview: '',
    running: false,
    session_id: `run-${n}`,
    unread: n % 2 === 0
  }))
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({ items, unread_count: 2 })
  const order = () => screen.getAllByText(/^Job /).map(node => node.textContent)
  const choose = async (name: string) => {
    fireEvent.click(screen.getByRole('combobox', { name: 'Sort inbox' }))
    fireEvent.click(await screen.findByRole('option', { name }))
  }
  await renderInbox(true)
  expect(order()).toEqual(['Job 2', 'Job 4', 'Job 1', 'Job 3'])
  await choose('Oldest first')
  expect(order()).toEqual(['Job 1', 'Job 2', 'Job 3', 'Job 4'])
  cleanup()
  await renderInbox(false)
  expect(order()).toEqual(['Job 1', 'Job 2', 'Job 3', 'Job 4'])
  await choose('Newest first')
  expect(order()).toEqual(['Job 4', 'Job 3', 'Job 2', 'Job 1'])
  expect($inboxItems.get().map(item => item.session_id)).toEqual(items.map(item => item.session_id))
})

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
