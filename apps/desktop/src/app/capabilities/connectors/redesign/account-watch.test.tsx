// Watching one account from the app's sheet, over the page's own request path: only the gateway's `request`
// is replaced, by a small backend that keeps the watched list.
import type { AwarenessStatusResult } from '@hermes/shared'
import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'

import { useDisconnectAccount } from '../data/mutations'
import type { AccountRow } from '../types'

import { AccountWatchRow, WatchStatusLine } from './account-watch'

const account = (id: string, status: AccountRow['status'] = 'active'): AccountRow => ({
  active: true,
  alias: 'Work',
  connection_id: id,
  connector: 'gmail',
  created_at: '2026-10-01T00:00:00Z',
  label: 'Gmail account',
  status,
  updated_at: '2026-10-01T00:00:00Z'
})

// Same app and same name: only the connection id tells them apart.
const FIRST = account('ca_first')
const SECOND = account('ca_second')

type SetParams = { account: string; on: boolean }

function backend(options: { missing?: boolean; refusal?: string; set?: (params: SetParams) => Promise<object> } = {}) {
  const writes: SetParams[] = []

  const status: AwarenessStatusResult = {
    accounts: [],
    alerts_today: 1,
    next_digest_at: '2026-12-26T07:30:00',
    waiting_for_digest: 3,
    watch_refusal: options.refusal ?? null,
    watchable_apps: ['gmail', 'googlecalendar', 'slack']
  }

  const request = vi.fn(async (method: string, params: SetParams) => {
    if (options.missing) {
      throw new JsonRpcGatewayError(`unknown method: ${method}`, { code: -32601 })
    }

    if (method === 'awareness.status') {
      return structuredClone(status)
    }

    if (method === 'connectors.accounts.remove') {
      status.accounts = []

      return { connection_id: 'ca_first', connector: 'gmail', status: 'removed' }
    }

    writes.push({ account: params.account, on: params.on })

    if (options.set) {
      return options.set(params)
    }

    const row = {
      app: 'gmail',
      connection_id: params.account.split('@')[1],
      key: params.account,
      label: 'gmail/Work',
      last_ok_at: new Date().toISOString(),
      paused: false
    }

    status.accounts = [...status.accounts.filter(other => other.key !== row.key), ...(params.on ? [row] : [])]

    return { changed: true, key: row.key, label: row.label, watching: params.on }
  })

  // SAFETY: the watch calls use only `request` on the primary socket.
  setPrimaryGateway({ request } as never)
  setPrimaryGatewayConnectionId('connection-1')

  return { request, writes }
}

const mount = (...accounts: AccountRow[]) =>
  render(
    <I18nProvider>
      <WatchStatusLine profile="default" />
      {accounts.map(row => (
        <AccountWatchRow account={row} disabled={false} key={row.connection_id} name="Work" profile="default" />
      ))}
    </I18nProvider>
  )

const switches = async () => (await screen.findAllByRole('switch')) as HTMLButtonElement[]
const checked = (node: HTMLElement) => node.getAttribute('aria-checked') === 'true'

beforeEach(() => queryClient.clear())

afterEach(() => {
  cleanup()
  queryClient.clear()
})

it('watches the account that was clicked, not its namesake, and turns it off again', async () => {
  const { writes } = backend()
  mount(FIRST, SECOND)
  const [first, second] = await switches()
  expect(screen.queryByText(/Watching/)).toBeNull()

  fireEvent.click(second)
  await screen.findByText(/^Last checked: /)
  expect([checked(first), checked(second)]).toEqual([false, true])
  expect(screen.getByText(/^Watching 1 account\. 1 alert today\. 3 items wait for the summary at 7:30/)).toBeTruthy()

  fireEvent.click(second)
  await waitFor(() => expect(screen.queryByText(/Watching/)).toBeNull())
  expect(checked(second)).toBe(false)
  expect(writes).toEqual([
    { account: 'gmail@ca_second', on: true },
    { account: 'gmail@ca_second', on: false }
  ])
})

it('flips at once, sends one write at a time, and goes back with the message of a refusal', async () => {
  let refuse: (error: Error) => void = () => undefined

  const { writes } = backend({
    set: () =>
      new Promise((_resolve, reject) => {
        refuse = reject
      })
  })

  const view = mount(FIRST)
  fireEvent.click((await switches())[0])
  await waitFor(() => expect(writes).toHaveLength(1))
  expect(checked((await switches())[0])).toBe(true)

  // Closing and reopening the sheet keeps the write that is underway.
  view.unmount()
  mount(FIRST)
  const [reopened] = await switches()
  expect(checked(reopened)).toBe(true)
  fireEvent.click(reopened)
  expect(writes).toHaveLength(1)

  refuse(
    new JsonRpcGatewayError('gmail is turned off for this agent.', { code: 4000, data: { reason: 'INVALID_PARAMS' } })
  )
  await waitFor(() => expect(checked(reopened)).toBe(false))
  expect(reopened.disabled).toBe(false)

  fireEvent.click(reopened)
  await waitFor(() => expect(writes).toHaveLength(2))
  refuse(
    new JsonRpcGatewayError('gmail is turned off for this agent.', { code: 4000, data: { reason: 'INVALID_PARAMS' } })
  )
  expect((await screen.findByRole('alert')).textContent).toBe('gmail is turned off for this agent.')
  expect(checked(reopened)).toBe(false)
})

it('shows a saved write’s warning under a switch that stays on', async () => {
  const warning = 'Needs signing in: `hermes connectors connect gmail --reconnect`.'

  backend({ set: async () => ({ changed: true, key: 'gmail@ca_first', label: 'gmail', warning, watching: true }) })
  mount(account('ca_first', 'expired'))
  fireEvent.click((await switches())[0])

  expect((await screen.findByRole('status')).textContent).toBe(
    'This account needs signing in again before Hermes can check it.'
  )
})

it('says why an agent cannot watch, with the switch disabled', async () => {
  const refusal = 'Only the default profile can watch accounts. Turn watching on there.'

  const { writes } = backend({ refusal })
  mount(FIRST)
  const [only] = await switches()

  expect(only.disabled).toBe(true)
  expect(screen.getByText('Only the default agent can watch accounts. Turn this on there.')).toBeTruthy()
  fireEvent.click(only)
  expect(writes).toEqual([])
})

it('stops counting an account as soon as it is removed', async () => {
  backend()
  mount(FIRST)
  fireEvent.click((await switches())[0])
  await screen.findByText(/^Watching 1 account/)

  const { result } = renderHook(() => useDisconnectAccount('default'))
  await act(async () => void (await result.current.disconnect('ca_first')))
  await waitFor(() => expect(screen.queryByText(/Watching/)).toBeNull())
})

it('shows nothing on a backend that does not know the feature', async () => {
  const { request } = backend({ missing: true })
  const { container } = mount(FIRST)

  await waitFor(() => expect(request).toHaveBeenCalled())
  await waitFor(() => expect(queryClient.isFetching()).toBe(0))
  expect(container.textContent).toBe('')
})
