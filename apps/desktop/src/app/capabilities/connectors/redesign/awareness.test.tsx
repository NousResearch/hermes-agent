import {
  type AwarenessAccountStatus,
  type AwarenessStatusResult,
  type ConnectorAccountRow,
  JsonRpcGatewayError
} from '@hermes/shared'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { setPrimaryGateway } from '@/store/gateway'

import {
  $awareness,
  awarenessFor,
  formatCostToday,
  refreshAwareness,
  setWatching,
  watchedEntry
} from '../data/awareness'
import type { ConnectorCardModel } from '../types'

import { AwarenessPanel } from './awareness-panel'
import { LocalServerCard } from './connection-sheet-parts'
import { ConnectorAppRow } from './connections-directory'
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
  name: 'Mailfeed',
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
    last_ok_at: null,
    last_status: null,
    mcp_server: null,
    paused: false,
    queued: 0,
    seen: 0,
    triage_calls: 0,
    triaged: 0,
    wakes: 0,
    ...partial
  }
}

/** A stand-in gateway that keeps consent the way the backend does and answers status from it. */
function serveAwareness(initial: AwarenessAccountStatus[] = [], extra: Partial<AwarenessStatusResult> = {}) {
  const watched = [...initial]

  const settings = {
    digest_at: '06:30',
    digest_source: 'activity',
    held_by_cap_today: 0,
    quiet_end: '07:00',
    quiet_start: '22:00'
  }

  const status = (): AwarenessStatusResult => ({
    accounts: [...watched],
    cost_today_usd: 0.0042,
    in_digest: 2,
    in_quiet_hours: false,
    next_digest_at: '2026-12-08T08:00:00-08:00',
    total_cost_usd: 0.0042,
    triage_calls: 5,
    triaged_today: 7,
    waiting: 1,
    wakes_today: 3,
    watchable_apps: ['gmail', 'googlecalendar', 'slack'],
    ...settings,
    ...extra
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

    return new Promise(() => undefined)
  })

  // SAFETY: the connector RPC layer calls only `request` on the primary socket in these tests.
  setPrimaryGateway({ request } as never)

  return request
}

const statusLines = () => screen.queryAllByText(/^(Off|Watching · .*)$/).map(node => node.textContent)

const calls = (request: ReturnType<typeof serveAwareness>, method: string) =>
  request.mock.calls.filter(([name]) => name === method).map(([, params]) => params)

function Watch({
  accounts,
  card,
  onReconnect = () => undefined
}: {
  accounts: ConnectorAccountRow[]
  card: ConnectorCardModel
  onReconnect?: () => void
}) {
  return <WatchCard accounts={accounts} canReconnect={false} card={card} onReconnect={onReconnect} profile={SCOPE} />
}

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

    renderWith(<Watch accounts={[ACCOUNT]} card={GMAIL} />)

    const toggle = await screen.findByRole('switch', { name: 'Let Hermes watch work' })
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(
      screen.getByText(
        'Hermes reads new mail, events and messages here to tell you what needs your attention. It never sends anything.'
      )
    ).toBeTruthy()
    expect(statusLines()).toEqual(['Off'])

    fireEvent.click(toggle)

    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail@conn_1', on: true }])
    // One status line, no second "now watching" notice.
    expect(statusLines()).toEqual(['Watching · not checked yet'])
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('turns off by the stored entry and shows a broken watcher', async () => {
    const request = serveAwareness([
      entry({
        app: 'gmail',
        broken: 'Watcher for gmail/work is broken: signed out',
        connection_id: 'conn_1',
        key: 'gmail@conn_1',
        label: 'gmail/work',
        last_check_at: new Date(Date.now() - 3 * 60_000).toISOString()
      })
    ])
    const onReconnect = vi.fn()

    renderWith(<Watch accounts={[ACCOUNT]} card={GMAIL} onReconnect={onReconnect} />)

    const toggle = await screen.findByRole('switch', { name: 'Let Hermes watch work' })
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect(statusLines()[0]).toMatch(/^Watching · last checked 3 min/)

    const notice = screen.getByRole('alert')
    expect(notice.querySelector('p')?.textContent).toBe(
      'Hermes couldn’t check work. It will try again; if this keeps happening, reconnect it.'
    )
    // The raw error lives only behind "Details".
    const details = within(notice).getByText('Details').closest('details') as HTMLElement
    expect(details.textContent).toContain('Watcher for gmail/work is broken: signed out')
    expect(notice.textContent?.replace(details.textContent ?? '', '')).not.toContain('gmail/work')
    fireEvent.click(within(notice).getByRole('button', { name: 'Reconnect' }))
    expect(onReconnect).toHaveBeenCalledTimes(1)

    fireEvent.click(toggle)

    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('false'))
    // Exactly the grant this row shows: never another one that only shares its label.
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail@conn_1', exact: true, on: false }])
  })

  it('after a reconnect with a new id, never shows the new account as watched and asks for consent again', async () => {
    const old = entry({
      app: 'gmail',
      connection_id: 'conn_old',
      key: 'gmail@conn_old',
      label: 'gmail/work',
      last_check_at: new Date(Date.now() - 60_000).toISOString()
    })

    const request = serveAwareness([old])

    const { container } = renderWith(
      <>
        <Watch accounts={[ACCOUNT]} card={GMAIL} />
        <AwarenessPanel cards={[GMAIL]} profile={SCOPE} />
      </>
    )

    const toggle = await screen.findByRole('switch', { name: 'Let Hermes watch work' })
    expect(toggle.getAttribute('aria-checked')).toBe('false') // the reconnected account is not watched
    const stale = screen.getByText(/earlier Gmail sign-in that is no longer connected/)
    expect(stale.textContent).toContain('Turn watching on for the account you reconnected')
    // The panel names the old sign-in as gone, not as watching.
    await waitFor(() => expect(container.querySelector('[data-awareness-account="gmail@conn_old"]')).not.toBeNull())
    const row = container.querySelector('[data-awareness-account="gmail@conn_old"]') as HTMLElement
    expect(within(row).getByText('no longer connected')).toBeTruthy()
    expect(row.textContent).not.toContain('Watching')

    fireEvent.click(screen.getByRole('button', { name: 'Stop watching the old sign-in' }))

    await waitFor(() => expect(screen.queryByText(/no longer connected/)).toBeNull())
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail@conn_old', exact: true, on: false }])
    expect(toggle.getAttribute('aria-checked')).toBe('false') // nothing was turned on for the user
  })

  it('keeps showing Watching when stopping fails, and says it could not change', async () => {
    const request = serveAwareness([
      entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work' })
    ])

    const serve = request.getMockImplementation()!

    request.mockImplementation(async (method: string, params: Record<string, unknown>) => {
      if (method === 'awareness.watch.set') {
        throw new Error('database is locked')
      }

      return serve(method, params)
    })

    renderWith(<Watch accounts={[ACCOUNT]} card={GMAIL} />)

    const toggle = await screen.findByRole('switch', { name: 'Let Hermes watch work' })
    fireEvent.click(toggle)

    expect((await screen.findByRole('alert')).textContent).toBe('Could not change watching: database is locked')
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect(statusLines()).toEqual(['Watching · not checked yet'])
  })

  it('a stop the Portal has not finished reads Off with only what the Portal said, never as cleaned up', async () => {
    const unconfirmed =
      'Stopped. Nous Portal hasn’t confirmed it yet; Hermes keeps asking and ignores anything it still sends.'

    const vendor =
      'Stopped. Nous Portal ended the watch; Gmail’s own cleanup is still finishing and is retried hourly. Hermes ignores anything it still sends.'

    // unconfirmed: the backend's own record (status.stopping), on the page and in the panel.
    serveAwareness([], { stopping: [{ app: null, connection_id: 'conn_1', state: 'unconfirmed' }] })

    const first = renderWith(
      <>
        <Watch accounts={[ACCOUNT]} card={GMAIL} />
        <AwarenessPanel cards={[GMAIL]} profile={SCOPE} />
      </>
    )

    expect((await screen.findByRole('switch', { name: 'Let Hermes watch work' })).getAttribute('aria-checked')).toBe(
      'false'
    )
    expect(statusLines()).toEqual(['Off'])
    await waitFor(() =>
      expect(first.container.querySelector('[data-slot="awareness-watch-stopping"]')?.textContent).toBe(unconfirmed)
    )
    expect(first.container.querySelector('[data-slot="awareness-stopping"]')?.textContent).toBe(`Gmail: ${unconfirmed}`)
    first.unmount()
    $awareness.set({})

    // cleanup_pending: what the Portal answered this window's stop (it is kept nowhere else).
    const request = serveAwareness([
      entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work' })
    ])

    const serve = request.getMockImplementation()!

    request.mockImplementation(async (method: string, params: Record<string, unknown>) => {
      const answer = await serve(method, params)

      return method === 'awareness.watch.set' && !params.on
        ? { ...(answer as object), portal: 'cleanup_pending' }
        : answer
    })

    const second = renderWith(<Watch accounts={[ACCOUNT]} card={GMAIL} />)
    const toggle = await screen.findByRole('switch', { name: 'Let Hermes watch work' })

    fireEvent.click(toggle)
    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('false'))
    await waitFor(() =>
      expect(second.container.querySelector('[data-slot="awareness-watch-stopping"]')?.textContent).toBe(vendor)
    )
    // Watching it again clears what the Portal said about the old stop.
    fireEvent.click(toggle)
    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
    expect(second.container.querySelector('[data-slot="awareness-watch-stopping"]')).toBeNull()
  })

  it('says how it checks, and a push only once a change really arrived by push', async () => {
    const watched = (partial: Partial<AwarenessAccountStatus>) =>
      entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work', ...partial })

    const ago = new Date(Date.now() - 2 * 60_000).toISOString()

    const cases: [Partial<AwarenessAccountStatus>, string][] = [
      [{ check_every_minutes: 5, coverage: 'feed' }, 'every 5 min'],
      // Registered only: the Portal set notifications up, nothing arrived by push. No push claim.
      [{ check_every_minutes: 5, coverage: 'feed', push: 'registered' }, 'every 5 min'],
      [
        { check_every_minutes: 5, coverage: 'feed', last_received: ago, last_received_via: 'push', push: 'delivering' },
        'every 5 min · pushed update received 2 min. ago'
      ],
      [{ coverage: 'checkin' }, 'a few times a day, when you’re usually active']
    ]

    for (const [partial, line] of cases) {
      $awareness.set({})
      serveAwareness([watched(partial)])

      const view = renderWith(<Watch accounts={[ACCOUNT]} card={GMAIL} />)

      await waitFor(() =>
        expect(view.container.querySelector('[data-slot="awareness-watch-reach"]')?.textContent).toBe(line)
      )
      view.unmount()
    }
  })

  it('offers a profile MCP server as mcp:<server> and nothing for an app without a watcher', async () => {
    serveAwareness()

    const { unmount } = renderWith(<Watch accounts={[]} card={MAILFEED} />)

    expect(await screen.findByRole('switch', { name: 'Let Hermes watch Mailfeed' })).toBeTruthy()
    // A local server without sign-in has no Reconnect to offer.
    expect(screen.queryByRole('button', { name: 'Reconnect' })).toBeNull()
    unmount()

    renderWith(<Watch accounts={[{ ...ACCOUNT, connector: 'notion' }]} card={{ ...GMAIL, slug: 'notion' }} />)
    await waitFor(() => expect($awareness.get()['local::default']?.status).toBeTruthy())
    expect(screen.queryByRole('switch')).toBeNull()
  })
})

describe("Watching a plugin's server", () => {
  it("offers a server a plugin brings like the user's own, as mcp:<server>", async () => {
    const request = serveAwareness()

    renderWith(<Watch accounts={[]} card={{ ...MAILFEED, plugin: 'mailplug' } as ConnectorCardModel} />)

    fireEvent.click(await screen.findByRole('switch', { name: 'Let Hermes watch Mailfeed' }))
    await waitFor(() => expect(calls(request, 'awareness.watch.set')).toHaveLength(1))
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'mcp:mailfeed', on: true }])
  })
})

describe('The daily limit', () => {
  it('is named in one line only once it held something back today', async () => {
    serveAwareness([], { held_by_cap_today: 3, wakes_today: 1 })

    renderWith(<AwarenessPanel cards={[MAILFEED]} profile={SCOPE} />)

    const today = await screen.findByRole('region', { name: 'Today' })
    expect(within(today).getByText('Hermes stepped in 1 time today')).toBeTruthy()
    expect(within(today).getByText('Daily limit reached: Hermes saved 3 more for your digest')).toBeTruthy()
  })
})

describe('watchedEntry', () => {
  it('matches an id-keyed entry by its connection only, a name-keyed one by its name', () => {
    const target = {
      alias: 'work',
      app: 'gmail',
      connectionId: 'conn_2',
      kind: 'hosted',
      name: 'work',
      only: false
    } as const
    const byId = entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work' })
    const byName = entry({ app: 'gmail', key: 'gmail/work', label: 'gmail/work' })

    const status = (accounts: AwarenessAccountStatus[]) => ({ accounts }) as AwarenessStatusResult

    expect(watchedEntry(status([byId]), target)).toBeUndefined()
    expect(watchedEntry(status([byName]), target)).toBe(byName)
  })
})

describe('Awareness panel', () => {
  it("shows today's numbers in plain words and, read-only, the learned digest time, never the cap", async () => {
    const request = serveAwareness([
      entry({
        key: 'mcp:mailfeed',
        label: 'mcp:mailfeed',
        last_check_at: new Date().toISOString(),
        mcp_server: 'mailfeed'
      }),
      entry({
        broken: 'Watcher for mcp:brokenfeed could not read',
        key: 'mcp:brokenfeed',
        label: 'mcp:brokenfeed',
        mcp_server: 'brokenfeed'
      })
    ])

    renderWith(<AwarenessPanel cards={[MAILFEED]} profile={SCOPE} />)

    const today = await screen.findByRole('region', { name: 'Today' })
    const stat = (label: string) => within(today).getByText(label).nextElementSibling?.textContent
    // No denominator: the daily cap is a budget guard, not a number to track.
    expect(within(today).getByText('Hermes stepped in 3 times today')).toBeTruthy()
    expect(today.textContent).not.toMatch(/12|Daily limit/)
    // Items, not the 5 model calls that sorted them.
    expect(stat('Items sorted')).toBe('7')
    expect(stat('Cost today')).toBe('under $0.01')
    expect(stat('Saved for your digest')).toBe('2 items')
    expect(within(today).getByText('Mailfeed')).toBeTruthy()
    expect(
      within(today).getByText(
        'Hermes couldn’t check brokenfeed. It will try again; if this keeps happening, reconnect it.'
      )
    ).toBeTruthy()

    const settings = screen.getByRole('region', { name: 'How Hermes steps in' })
    const value = (label: string) => within(settings).getByText(label).nextElementSibling?.textContent
    expect(settings.textContent).not.toMatch(/12|per day|a day/)
    expect(value('Daily digest')).toMatch(/^6:30\s?AM \(shortly after your day usually starts\)$/)
    expect(within(settings).getByText('Hermes only steps in for important senders')).toBeTruthy()
    // Nothing to edit, and nothing is ever written.
    expect(within(settings).queryByRole('textbox')).toBeNull()
    expect(settings.querySelector('input')).toBeNull()
    expect(calls(request, 'config.set')).toEqual([])
  })

  it('picks up a background tick while it is on screen, and stops polling while hidden', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      const request = serveAwareness([entry({ key: 'mcp:mailfeed', label: 'mcp:mailfeed', mcp_server: 'mailfeed' })])
      const answer = request.getMockImplementation()!
      let wakes = 3

      request.mockImplementation(async (method: string, params: Record<string, unknown>) =>
        method === 'awareness.status'
          ? { ...((await answer(method, params)) as AwarenessStatusResult), wakes_today: wakes }
          : answer(method, params)
      )

      renderWith(<AwarenessPanel cards={[MAILFEED]} profile={SCOPE} />)

      const today = await screen.findByRole('region', { name: 'Today' })
      const stepped = () => within(today).getByText(/^Hermes stepped in/).textContent
      expect(stepped()).toBe('Hermes stepped in 3 times today')

      wakes = 4 // the awareness tick woke Hermes in the background
      await vi.advanceTimersByTimeAsync(30_000)
      await waitFor(() => expect(stepped()).toBe('Hermes stepped in 4 times today'))

      Object.defineProperty(window.document, 'hidden', { configurable: true, value: true })
      window.document.dispatchEvent(new Event('visibilitychange'))
      const before = calls(request, 'awareness.status').length
      await vi.advanceTimersByTimeAsync(90_000)
      expect(calls(request, 'awareness.status').length).toBe(before)
    } finally {
      Object.defineProperty(window.document, 'hidden', { configurable: true, value: false })
      vi.useRealTimers()
    }
  })

  it('says what sorted today, who Hermes treats as important and why, and the quiet hours it learned', async () => {
    const request = serveAwareness([entry({ key: 'mcp:mailfeed', label: 'mcp:mailfeed', mcp_server: 'mailfeed' })])
    const answer = request.getMockImplementation()!

    request.mockImplementation(async (method: string, params: Record<string, unknown>) =>
      method === 'awareness.status'
        ? {
            ...((await answer(method, params)) as AwarenessStatusResult),
            people: [
              {
                name: 'Dana Lee',
                reason: 'you reply within an hour',
                reasons: ['reply_hour', 'emailed_often'],
                sent: 14
              }
            ],
            quiet_end: '07:00',
            quiet_source: 'activity',
            quiet_start: '23:00',
            sorted_by_model: 'anthropic/claude-haiku-5.5',
            triage_model: 'anthropic/claude-haiku-5.5',
            triaged_by_model_today: 5
          }
        : answer(method, params)
    )

    renderWith(<AwarenessPanel cards={[MAILFEED]} profile={SCOPE} />)

    const today = await screen.findByRole('region', { name: 'Today' })
    expect(within(today).getByText('sorted by anthropic/claude-haiku-5.5')).toBeTruthy()
    expect(within(today).getByText('Hermes treats these people as important')).toBeTruthy()
    expect(within(today).getByText('Dana Lee')).toBeTruthy()
    expect(within(today).getByText('you reply within an hour and you’ve emailed them 14 times in 90 days')).toBeTruthy()

    const settings = screen.getByRole('region', { name: 'How Hermes steps in' })
    expect(within(settings).getByText('11 PM–7 AM (from when you’re usually active)')).toBeTruthy()
    // Learned, not set: no field to edit them.
    expect(within(settings).queryByLabelText(/Quiet hours/)).toBeNull()
  })

  it('says nothing is watched when the list is empty, and names no sorting model before anything was sorted', async () => {
    serveAwareness([], { triage_model: 'fake-model', triaged_today: 0 })

    renderWith(<AwarenessPanel cards={[]} profile={SCOPE} />)

    expect((await screen.findByText(/not watching any account/)).textContent).toContain('Let Hermes watch this')
    expect(screen.queryByText(/sorted by/)).toBeNull()
  })

  it('hides itself and the switch, without an error, on a backend that has no watching', async () => {
    for (const answer of [
      () => Promise.reject(new JsonRpcGatewayError('unknown method: awareness.status', { code: -32601 })),
      () => Promise.resolve({})
    ]) {
      const request = vi.fn(async (method: string) => (method === 'awareness.status' ? answer() : {}))

      // SAFETY: the connector RPC layer calls only `request` on the primary socket in these tests.
      setPrimaryGateway({ request } as never)
      $awareness.set({})

      const { container } = renderWith(
        <>
          <AwarenessPanel cards={[]} profile={SCOPE} />
          <Watch accounts={[ACCOUNT]} card={GMAIL} />
        </>
      )

      await waitFor(() => expect(request.mock.calls.some(([method]) => method === 'awareness.status')).toBe(true))
      await waitFor(() => expect(awarenessFor($awareness.get(), SCOPE).loading).toBe(false))
      expect(container.textContent).toBe('')
      cleanup()
    }
  })
})

describe('a watched local server', () => {
  it('says it is in use for watching instead of "On, unused"', () => {
    const local = { serverEnabled: true, serverName: 'mailfeed', state: 'connected', unused: true } as never

    renderWith(<LocalServerCard card={MAILFEED} local={local} onAuthenticate={() => undefined} watching />)
    expect(screen.getByText('In use for watching')).toBeTruthy()
    expect(screen.queryByText('On, unused')).toBeNull()
    cleanup()

    renderWith(<LocalServerCard card={MAILFEED} local={local} onAuthenticate={() => undefined} />)
    expect(screen.getByText('On, unused')).toBeTruthy()
  })

  it('says the same on its Connections row as on its sheet', () => {
    const unused = { ...MAILFEED, stateWord: 'serverOnUnused' } as ConnectorCardModel
    const row = (watching: boolean) =>
      renderWith(
        <ConnectorAppRow
          busy={false}
          card={unused}
          onCta={() => undefined}
          onOpen={() => undefined}
          watching={watching}
        />
      )

    row(true)
    expect(screen.getByText('In use for watching')).toBeTruthy()
    expect(screen.queryByText('On, unused')).toBeNull()
    cleanup()

    row(false)
    expect(screen.getByText('On, unused')).toBeTruthy()
  })
})

describe('formatCostToday', () => {
  it('reads under a cent as words and otherwise shows two decimals', () => {
    expect(formatCostToday(0, 'under $0.01')).toBe('$0.00')
    expect(formatCostToday(0.0006, 'under $0.01')).toBe('under $0.01')
    expect(formatCostToday(1.234, 'under $0.01')).toBe('$1.23')
  })
})

describe('watch status line', () => {
  it('says "couldn’t check" when the latest check failed, and when it last worked', async () => {
    const minutesAgo = (n: number) => new Date(Date.now() - n * 60_000).toISOString()

    serveAwareness([
      entry({
        broken: 'Watcher for mcp:mailfeed could not read its changes',
        key: 'mcp:mailfeed',
        label: 'mcp:mailfeed',
        last_check_at: minutesAgo(3),
        last_ok_at: minutesAgo(120),
        last_status: 'error',
        mcp_server: 'mailfeed'
      })
    ])

    renderWith(<Watch accounts={[]} card={MAILFEED} />)

    await screen.findByRole('switch', { name: 'Let Hermes watch Mailfeed' })
    const [line] = statusLines()
    expect(line).toMatch(/^Watching · couldn’t check 3 min.* · last worked 2 h/)
    expect(line).not.toContain('last checked')
    // The notice stays below the line.
    expect(screen.getByRole('alert').textContent).toContain('Hermes couldn’t check Mailfeed.')
  })

  it('names no earlier success when the account never worked', async () => {
    serveAwareness([
      entry({
        key: 'mcp:mailfeed',
        label: 'mcp:mailfeed',
        last_check_at: new Date(Date.now() - 43_000).toISOString(),
        last_status: 'error',
        mcp_server: 'mailfeed'
      })
    ])

    renderWith(<Watch accounts={[]} card={MAILFEED} />)

    await screen.findByRole('switch', { name: 'Let Hermes watch Mailfeed' })
    expect(statusLines()).toEqual([expect.stringMatching(/^Watching · couldn’t check 43 sec.* ago$/)])
  })
})

describe('review round (#165938, BearHuddleston)', () => {
  it('a poll that started before a toggle never reverts the switch when it answers last', async () => {
    const request = serveAwareness()
    const serve = request.getMockImplementation()!
    let release: (value: unknown) => void = () => undefined

    // The poll answers whatever it read back then: nothing watched yet.
    request.mockImplementationOnce(
      async () =>
        new Promise(resolve => {
          release = resolve
        }) as never
    )
    const watchedBefore = () => serve('awareness.status', {})

    const stale = refreshAwareness(SCOPE) // the background poll, held
    const before = await watchedBefore() // what it will answer: nothing watched
    await setWatching(SCOPE, 'gmail@conn_1', true)
    expect(awarenessFor($awareness.get(), SCOPE).status?.accounts.map(a => a.key)).toEqual(['gmail@conn_1'])

    release(before)
    await stale

    expect(awarenessFor($awareness.get(), SCOPE).status?.accounts.map(a => a.key)).toEqual(['gmail@conn_1'])
  })

  it('a reply with a malformed clock hides the panel instead of throwing', async () => {
    for (const bad of ['', '99:99', 'invalid']) {
      $awareness.set({})
      serveAwareness([], { quiet_start: bad })
      await refreshAwareness(SCOPE)
      expect(awarenessFor($awareness.get(), SCOPE).status).toBeNull()
    }
  })

  it("an account retired on the Portal reads no longer connected, even as the app's only one", async () => {
    serveAwareness([entry({ app: 'gmail', connection_id: 'conn_old', key: 'gmail@conn_old', label: 'gmail/work' })])

    const retired = {
      ...GMAIL,
      ways: {
        ...GMAIL.ways,
        hosted: { ...GMAIL.ways.hosted!, accounts: [], retiredAccounts: [{ ...ACCOUNT, connection_id: 'conn_old' }] }
      }
    } as ConnectorCardModel

    const { container } = renderWith(<AwarenessPanel cards={[retired]} profile={SCOPE} />)

    await waitFor(() =>
      expect(
        container.querySelector('[data-awareness-account="gmail@conn_old"] [data-slot="awareness-account-status"]')
          ?.textContent
      ).toBe('no longer connected')
    )
  })

  it('a connection watched again is not also listed as stopping', async () => {
    serveAwareness([entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work' })], {
      stopping: [{ app: null, connection_id: 'conn_1', state: 'unconfirmed' }]
    })

    const { container } = renderWith(<AwarenessPanel cards={[GMAIL]} profile={SCOPE} />)

    await waitFor(() => expect(container.querySelector('[data-awareness-account="gmail@conn_1"]')).not.toBeNull())
    expect(container.querySelector('[data-slot="awareness-stopping"]')).toBeNull()
  })

  it('a status load failure says so and recovers on Try again', async () => {
    const request = serveAwareness()
    const serve = request.getMockImplementation()!

    request.mockImplementationOnce(async () => {
      throw new Error('gateway restarting')
    })

    renderWith(<AwarenessPanel cards={[]} profile={SCOPE} />)

    expect((await screen.findByRole('alert')).textContent).toContain('Could not load awareness.')
    request.mockImplementation(serve)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText(/not watching any account/)).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('shows the warning the backend returns with a successful switch', async () => {
    const request = serveAwareness()
    const serve = request.getMockImplementation()!

    request.mockImplementation(async (method: string, params: Record<string, unknown>) => {
      const answer = await serve(method, params)

      return method === 'awareness.watch.set'
        ? { ...(answer as object), warning: 'Not signed in to Nous Portal yet: Hermes watches it once you are.' }
        : answer
    })

    renderWith(<Watch accounts={[ACCOUNT]} card={GMAIL} />)
    fireEvent.click(await screen.findByRole('switch', { name: 'Let Hermes watch work' }))

    expect((await screen.findByRole('alert')).textContent).toBe(
      'Not signed in to Nous Portal yet: Hermes watches it once you are.'
    )
  })
})

describe('independent re-review (0eeef0cc)', () => {
  const SECOND: ConnectorAccountRow = { ...ACCOUNT, alias: null, connection_id: 'conn_2', label: 'Gmail 2' }
  const TWO = {
    ...GMAIL,
    ways: { ...GMAIL.ways, hosted: { ...GMAIL.ways.hosted!, accounts: [ACCOUNT, SECOND] } }
  } as ConnectorCardModel

  it('an unnamed account among several says to name it first and cannot be turned on', async () => {
    const request = serveAwareness()

    const { container } = renderWith(<Watch accounts={[ACCOUNT, SECOND]} card={TWO} />)

    const unnamed = await screen.findByRole('switch', { name: 'Let Hermes watch Gmail 2' })
    expect(unnamed.hasAttribute('disabled')).toBe(true)
    expect(
      container.querySelector('[data-watch-target="gmail@conn_2"] [data-slot="awareness-watch-name-first"]')
        ?.textContent
    ).toBe('Name this account first (Rename, in its menu) so Hermes can tell it apart from your other Gmail accounts.')
    fireEvent.click(unnamed)
    expect(calls(request, 'awareness.watch.set')).toEqual([])

    // The named one is offered as before.
    expect(screen.getByRole('switch', { name: 'Let Hermes watch work' }).hasAttribute('disabled')).toBe(false)
    expect(
      container.querySelector('[data-watch-target="gmail@conn_1"] [data-slot="awareness-watch-name-first"]')
    ).toBeNull()
  })

  it('a legacy entry keyed by the bare app covers the app only while it has one account', async () => {
    const legacy = entry({ app: 'gmail', key: 'gmail', label: 'gmail' })
    const sole = {
      alias: null,
      app: 'gmail',
      connectionId: 'conn_1',
      kind: 'hosted',
      name: 'work',
      only: true
    } as const
    const status = { accounts: [legacy] } as unknown as AwarenessStatusResult

    expect(watchedEntry(status, sole)?.key).toBe('gmail')
    expect(watchedEntry(status, { ...sole, only: false })).toBeUndefined()
    expect(watchedEntry(status, { ...sole, alias: 'work', connectionId: 'conn_2', only: false })).toBeUndefined()

    serveAwareness([legacy])
    renderWith(<Watch accounts={[ACCOUNT, SECOND]} card={TWO} />)

    for (const name of ['work', 'Gmail 2']) {
      expect(
        (await screen.findByRole('switch', { name: `Let Hermes watch ${name}` })).getAttribute('aria-checked')
      ).toBe('false')
    }
  })

  it('a legacy grant never stands for an account the user turned off beside it: Off, and offered to stop', async () => {
    // As the backend reports it: it reads nothing, so it is inactive (not running), never on a cadence.
    const legacy = entry({ app: 'gmail', declined_connections: ['conn_1'], inactive: true, key: 'gmail', label: 'gmail' })
    const sole = { alias: null, app: 'gmail', connectionId: 'conn_1', kind: 'hosted', name: 'work', only: true } as const

    expect(watchedEntry({ accounts: [legacy] } as unknown as AwarenessStatusResult, sole)).toBeUndefined()
    // Nor a replacement under the same name (a reconnect's new connection): only a new watch consents.
    const replacement = { ...sole, connectionId: 'conn_2' }
    expect(watchedEntry({ accounts: [legacy] } as unknown as AwarenessStatusResult, replacement)).toBeUndefined()

    const request = serveAwareness([legacy])
    const { container } = renderWith(
      <>
        <Watch accounts={[ACCOUNT]} card={GMAIL} />
        <AwarenessPanel cards={[GMAIL]} profile={SCOPE} />
      </>
    )

    expect((await screen.findByRole('switch', { name: 'Let Hermes watch work' })).getAttribute('aria-checked')).toBe(
      'false'
    )
    // The panel never shows it watching on a cadence: not running, no reach line.
    await waitFor(() => expect(container.querySelector('[data-awareness-account="gmail"]')).not.toBeNull())
    const row = container.querySelector('[data-awareness-account="gmail"]') as HTMLElement
    expect(within(row).getByText('Watching · not running: its watcher is off or missing')).toBeTruthy()
    expect(row.querySelector('[data-slot="awareness-account-reach"]')).toBeNull()

    // Its Stop stays on the app page and removes exactly that grant.
    const grant = container.querySelector('[data-awareness-grant="gmail"]') as HTMLElement
    fireEvent.click(within(grant).getByRole('button', { name: 'Stop this watch' }))
    await waitFor(() => expect(container.querySelector('[data-awareness-grant="gmail"]')).toBeNull())
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail', exact: true, on: false }])
  })

  it('a bare legacy grant with two accounts is offered to stop, exactly, and binds to neither', async () => {
    const legacy = entry({ app: 'gmail', key: 'gmail', label: 'gmail' })
    const valid = entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work' })
    const request = serveAwareness([legacy, valid])

    const { container } = renderWith(<Watch accounts={[ACCOUNT, SECOND]} card={TWO} />)

    const grant = await waitFor(() => {
      const found = container.querySelector('[data-awareness-grant="gmail"]')
      expect(found).not.toBeNull()
      return found!
    })
    expect(grant.textContent).toContain('Hermes has a saved watch “gmail” that names no single Gmail account here')
    // Neither account is shown as watched by it; the valid id-keyed watch stays on.
    expect(screen.getByRole('switch', { name: 'Let Hermes watch work' }).getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('switch', { name: 'Let Hermes watch Gmail 2' }).getAttribute('aria-checked')).toBe('false')

    fireEvent.click(within(grant as HTMLElement).getByRole('button', { name: 'Stop this watch' }))

    await waitFor(() => expect(container.querySelector('[data-awareness-grant="gmail"]')).toBeNull())
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail', exact: true, on: false }])
    expect(screen.getByRole('switch', { name: 'Let Hermes watch work' }).getAttribute('aria-checked')).toBe('true')
  })

  it('an account whose watcher is off or missing reads not running, with no cadence', async () => {
    serveAwareness([
      entry({ app: 'gmail', connection_id: 'conn_1', inactive: true, key: 'gmail@conn_1', label: 'gmail/work' })
    ])

    const { container } = renderWith(<Watch accounts={[ACCOUNT]} card={GMAIL} />)

    await waitFor(() =>
      expect(container.querySelector('[data-slot="awareness-watch-status"]')?.textContent).toBe(
        'Watching · not running: its watcher is off or missing'
      )
    )
    expect(container.querySelector('[data-slot="awareness-watch-reach"]')).toBeNull()
  })

  it("names triage's reason when the newest change needed you or went to the digest, never an ignored one", async () => {
    const at = (verdict: string, reason: string) =>
      entry({
        key: 'mcp:mailfeed',
        label: 'mcp:mailfeed',
        last_reason: reason,
        last_verdict: verdict,
        mcp_server: 'mailfeed'
      })

    const cases: [AwarenessAccountStatus, null | string][] = [
      [at('needs_now', 'Dana asks for a signature by 5pm'), 'Latest that needed you: Dana asks for a signature by 5pm'],
      [at('digest', 'A weekly newsletter'), 'Latest saved for your digest: A weekly newsletter'],
      [at('ignore', 'An automated receipt'), null],
      [at('needs_now', '  '), null]
    ]

    for (const [row, line] of cases) {
      $awareness.set({})
      serveAwareness([row])

      const view = renderWith(<AwarenessPanel cards={[MAILFEED]} profile={SCOPE} />)

      await waitFor(() =>
        expect(view.container.querySelector('[data-awareness-account="mcp:mailfeed"]')).not.toBeNull()
      )
      expect(view.container.querySelector('[data-slot="awareness-account-reason"]')?.textContent ?? null).toBe(line)
      view.unmount()
    }
  })

  it('names the sorting model only when a model call sorted something, not for items sorted in code', async () => {
    // The configured (or last tried) model is not credit: only the model of a call that gave verdicts.
    serveAwareness([], {
      sorted_by_model: '',
      triage_model: 'fake-model',
      triaged_by_model_today: 0,
      triaged_today: 12
    })

    renderWith(<AwarenessPanel cards={[]} profile={SCOPE} />)

    await screen.findByText(/not watching any account/)
    expect(screen.getByText('12')).toBeTruthy()
    expect(screen.queryByText(/sorted by/)).toBeNull()
  })
})

describe('review round (#165938, profile scope)', () => {
  it('in a profile that cannot watch, offers no switch to turn on, only the reason; stopping still works', async () => {
    const refusal = 'Only your main Hermes (the default profile) watches accounts and reaches out; turn watching on there.'
    const SECOND: ConnectorAccountRow = { ...ACCOUNT, alias: 'home', connection_id: 'conn_2', label: 'Gmail 2' }
    const TWO = {
      ...GMAIL,
      ways: { ...GMAIL.ways, hosted: { ...GMAIL.ways.hosted!, accounts: [ACCOUNT, SECOND] } }
    } as ConnectorCardModel
    const legacy = entry({ app: 'gmail', key: 'gmail', label: 'gmail' })
    const valid = entry({ app: 'gmail', connection_id: 'conn_1', key: 'gmail@conn_1', label: 'gmail/work' })
    const request = serveAwareness([legacy, valid], { watch_refusal: refusal })

    const { container } = renderWith(<Watch accounts={[ACCOUNT, SECOND]} card={TWO} />)

    await waitFor(() => expect(container.querySelector('[data-slot="awareness-watch-refused"]')?.textContent).toBe(refusal))
    // No switch that could only fail: the unwatched account has none; the watched one can be turned off.
    expect(screen.queryByRole('switch', { name: 'Let Hermes watch home' })).toBeNull()
    const on = screen.getByRole('switch', { name: 'Let Hermes watch work' })
    expect(on.getAttribute('aria-checked')).toBe('true')
    expect(within(container.querySelector('[data-awareness-grant="gmail"]') as HTMLElement).getByRole('button', {
      name: 'Stop this watch'
    })).toBeTruthy()

    fireEvent.click(on)

    await waitFor(() => expect(screen.queryByRole('switch', { name: 'Let Hermes watch work' })).toBeNull())
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail@conn_1', exact: true, on: false }])
  })
})
