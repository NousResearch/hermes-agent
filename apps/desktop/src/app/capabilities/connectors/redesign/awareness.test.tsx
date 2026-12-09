import type { AwarenessAccountStatus, AwarenessStatusResult, ConnectorAccountRow } from '@hermes/shared'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { setPrimaryGateway } from '@/store/gateway'

import { $awareness, formatCostToday, watchedEntry } from '../data/awareness'
import type { ConnectorCardModel } from '../types'

import { AwarenessPanel } from './awareness-panel'
import { LocalServerCard } from './connection-sheet-parts'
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

/** A stand-in gateway that keeps consent and settings the way the backend does and answers status from them. */
function serveAwareness(initial: AwarenessAccountStatus[] = []) {
  const watched = [...initial]
  const settings = { digest_at: '08:00', max_wakes_per_day: 12, quiet_end: '07:00', quiet_start: '22:00' }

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
    expect(calls(request, 'awareness.watch.set')).toEqual([{ account: 'gmail@conn_1', on: false }])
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
  it("shows today's numbers in plain words and saves the digest time through config.set", async () => {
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
    expect(stat('Times Hermes stepped in')).toBe('3 of 12 today')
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

    const settings = screen.getByRole('region', { name: 'Settings' })
    expect(within(settings).getByText('Most times per day')).toBeTruthy()
    expect(within(settings).getByText('Hermes holds anything past this for your digest')).toBeTruthy()
    expect(within(settings).getByText('Hermes only steps in for important senders')).toBeTruthy()

    const digest = screen.getByLabelText('Daily digest')
    fireEvent.change(digest, { target: { value: '09:30' } })
    fireEvent.blur(digest)

    await waitFor(() => expect(calls(request, 'config.set')).toEqual([{ key: 'awareness.digest_at', value: '09:30' }]))
    await waitFor(() => expect((screen.getByLabelText('Daily digest') as HTMLInputElement).value).toBe('09:30'))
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
      const stepped = () => within(today).getByText('Times Hermes stepped in').nextElementSibling?.textContent
      expect(stepped()).toBe('3 of 12 today')

      wakes = 4 // the awareness tick woke Hermes in the background
      await vi.advanceTimersByTimeAsync(30_000)
      await waitFor(() => expect(stepped()).toBe('4 of 12 today'))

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
            triage_model: 'anthropic/claude-haiku-5.5'
          }
        : answer(method, params)
    )

    renderWith(<AwarenessPanel cards={[MAILFEED]} profile={SCOPE} />)

    const today = await screen.findByRole('region', { name: 'Today' })
    expect(within(today).getByText('sorted by anthropic/claude-haiku-5.5')).toBeTruthy()
    expect(within(today).getByText('Hermes treats these people as important')).toBeTruthy()
    expect(within(today).getByText('Dana Lee')).toBeTruthy()
    expect(within(today).getByText('you reply within an hour and you’ve emailed them 14 times in 90 days')).toBeTruthy()

    const settings = screen.getByRole('region', { name: 'Settings' })
    expect(within(settings).getByText('11 PM–7 AM (from when you’re usually active)')).toBeTruthy()
    // Learned, not set: no field to edit them.
    expect(within(settings).queryByLabelText(/Quiet hours/)).toBeNull()
  })

  it('says nothing is watched when the list is empty', async () => {
    serveAwareness()

    renderWith(<AwarenessPanel cards={[]} profile={SCOPE} />)

    expect((await screen.findByText(/not watching any account/)).textContent).toContain('Let Hermes watch this')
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
