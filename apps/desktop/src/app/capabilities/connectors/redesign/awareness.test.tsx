import type { AwarenessAccountStatus, AwarenessStatusResult, ConnectorAccountRow } from '@hermes/shared'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { setPrimaryGateway } from '@/store/gateway'

import { $awareness, watchedEntry } from '../data/awareness'
import type { ConnectorCardModel } from '../types'

import { AwarenessPanel } from './awareness-panel'
import { WatchCard } from './watch-card'

const SCOPE = 'default'

const ACCOUNT: ConnectorAccountRow = {
  active: true,
  alias: 'work',
  connection_id: 'conn_1',
  connector: 'gmail',
  created_at: '2026-12-01T00:00:00Z',
  label: 'Gmail account',
  status: 'active',
  updated_at: '2026-12-01T00:00:00Z'
}

const GMAIL = {
  inCatalog: true,
  name: 'Gmail',
  residency: 'hosted',
  slug: 'gmail',
  state: 'on',
  stateWord: 'connected',
  ways: { hosted: { accounts: [ACCOUNT], connected: true, state: 'on' }, local: null }
} as unknown as ConnectorCardModel

const MAILFEED = {
  inCatalog: false,
  name: 'mailfeed',
  residency: 'local',
  slug: 'mailfeed',
  state: 'on',
  stateWord: 'connected',
  ways: { hosted: null, local: { serverEnabled: true, serverName: 'mailfeed', state: 'on' } }
} as unknown as ConnectorCardModel

function entry(
  partial: Partial<AwarenessAccountStatus> & Pick<AwarenessAccountStatus, 'key' | 'label'>
): AwarenessAccountStatus {
  return {
    app: null,
    broken: null,
    cap_holds: 0,
    connection_id: null,
    cost_usd: 0,
    last_check_at: null,
    last_status: null,
    mcp_server: null,
    paused: false,
    queued: 0,
    seen: 0,
    triage_calls: 0,
    wakes: 0,
    ...partial
  }
}

/** A stand-in gateway that keeps consent and settings the way the backend does and answers status from them. */
function serveAwareness(initial: AwarenessAccountStatus[] = []) {
  const watched = [...initial]
  const settings = { digest_at: '08:00', max_wakes_per_day: 12, quiet_end: '07:00', quiet_start: '22:00' }

  const status = (): AwarenessStatusResult => ({
    accounts: [...watched],
    in_digest: 2,
    in_quiet_hours: false,
    next_digest_at: '2026-12-08T08:00:00-08:00',
    total_cost_usd: 0.0042,
    triage_calls: 5,
    waiting: 1,
    wakes_today: 3,
    watchable_apps: ['gmail', 'googlecalendar', 'slack'],
    ...settings
  })

  const request = vi.fn(async (method: string, params: Record<string, unknown>) => {
    if (method === 'awareness.status') {
      return status()
    }

    if (method === 'awareness.watch.set') {
      const account = String(params.account)
      const at = account.indexOf('@')
      const key = account

      if (params.on) {
        watched.push(
          entry(
            at > 0
              ? { app: 'gmail', connection_id: account.slice(at + 1), key, label: 'gmail/work' }
              : { key, label: key, mcp_server: account.slice(4) }
          )
        )
      } else {
        watched.splice(
          watched.findIndex(row => row.key === key),
          1
        )
      }

      return { changed: true, key, label: key, warning: null, watching: Boolean(params.on) }
    }

    if (method === 'config.set') {
      const key = String(params.key)

      if (key === 'awareness.digest_at') {
        settings.digest_at = String(params.value)
      }

      return { key, value: params.value }
    }

    return new Promise(() => undefined)
  })

  // SAFETY: the connector RPC layer calls only `request` on the primary socket in these tests.
  setPrimaryGateway({ request } as never)

  return request
}

const calls = (request: ReturnType<typeof serveAwareness>, method: string) =>
  request.mock.calls.filter(([name]) => name === method).map(([, params]) => params)

function renderWith(node: React.ReactNode) {
  return render(<I18nProvider initialLocale="en">{node}</I18nProvider>)
}

beforeEach(() => {
  $awareness.set({})
})

afterEach(() => {
  cleanup()
  setPrimaryGateway(null)
})

describe('Let Hermes watch this', () => {
  it('is off by default and turning it on asks the backend for that exact connection', async () => {
    const request = serveAwareness()

    renderWith(<WatchCard accounts={[ACCOUNT]} card={GMAIL} profile={SCOPE} />)

    const toggle = await screen.findByRole('switch', { name: 'Let Hermes watch work' })
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(screen.getByText(/never sends anything/)).toBeTruthy()

    fireEvent.click(toggle)

    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail@conn_1', on: true }])
    expect(screen.getByRole('status').textContent).toBe('Hermes is watching work')
  })

  it('turns off by the stored entry and shows a broken watcher', async () => {
    const request = serveAwareness([
      entry({
        app: 'gmail',
        broken: 'Watcher for gmail/work is broken: signed out',
        connection_id: 'conn_1',
        key: 'gmail@conn_1',
        label: 'gmail/work'
      })
    ])

    renderWith(<WatchCard accounts={[ACCOUNT]} card={GMAIL} profile={SCOPE} />)

    const toggle = await screen.findByRole('switch', { name: 'Let Hermes watch work' })
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('alert').textContent).toContain('signed out')

    fireEvent.click(toggle)

    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('false'))
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail@conn_1', on: false }])
  })

  it('offers a profile MCP server as mcp:<server> and nothing for an app without a watcher', async () => {
    serveAwareness()

    const { unmount } = renderWith(<WatchCard accounts={[]} card={MAILFEED} profile={SCOPE} />)

    expect(await screen.findByRole('switch', { name: 'Let Hermes watch mailfeed' })).toBeTruthy()
    unmount()

    renderWith(
      <WatchCard accounts={[{ ...ACCOUNT, connector: 'notion' }]} card={{ ...GMAIL, slug: 'notion' }} profile={SCOPE} />
    )
    await waitFor(() => expect($awareness.get()['local::default']?.status).toBeTruthy())
    expect(screen.queryByRole('switch')).toBeNull()
  })
})

describe('watchedEntry', () => {
  it('matches an id-keyed entry by its connection only, a name-keyed one by its name', () => {
    const target = { alias: 'work', app: 'gmail', connectionId: 'conn_2', kind: 'hosted', name: 'work' } as const
    const byId = entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work' })
    const byName = entry({ app: 'gmail', key: 'gmail/work', label: 'gmail/work' })

    const status = (accounts: AwarenessAccountStatus[]) => ({ accounts }) as AwarenessStatusResult

    expect(watchedEntry(status([byId]), target)).toBeUndefined()
    expect(watchedEntry(status([byName]), target)).toBe(byName)
  })
})

describe('Awareness panel', () => {
  it("shows today's numbers and saves the digest time through config.set", async () => {
    const request = serveAwareness([
      entry({
        key: 'mcp:mailfeed',
        label: 'mcp:mailfeed',
        last_check_at: new Date().toISOString(),
        mcp_server: 'mailfeed'
      })
    ])

    renderWith(<AwarenessPanel profile={SCOPE} />)

    const stats = await screen.findByText('3 of 12')
    expect(within(stats.closest('dl') as HTMLElement).getByText('5')).toBeTruthy()
    expect(screen.getByText('$0.0042')).toBeTruthy()
    expect(screen.getByText('mcp:mailfeed')).toBeTruthy()

    const digest = screen.getByLabelText('Daily digest')
    fireEvent.change(digest, { target: { value: '09:30' } })
    fireEvent.blur(digest)

    await waitFor(() => expect(calls(request, 'config.set')).toEqual([{ key: 'awareness.digest_at', value: '09:30' }]))
    await waitFor(() => expect((screen.getByLabelText('Daily digest') as HTMLInputElement).value).toBe('09:30'))
  })

  it('says nothing is watched when the list is empty', async () => {
    serveAwareness()

    renderWith(<AwarenessPanel profile={SCOPE} />)

    expect((await screen.findByText(/not watching any account/)).textContent).toContain('Let Hermes watch this')
  })
})
