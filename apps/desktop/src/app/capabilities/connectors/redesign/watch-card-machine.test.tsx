// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { I18nProvider } from '@/i18n'

import { $awareness } from '../data/awareness'
import type { ConnectorCardModel } from '../types'

import { WatchCard } from './watch-card'

const requestGatewayForAgent = vi.hoisted(() => vi.fn(async (..._args: unknown[]): Promise<unknown> => ({})))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent
}))

const MAILFEED = {
  inCatalog: false,
  name: 'Mailfeed',
  residency: 'local',
  slug: 'mailfeed',
  state: 'on',
  stateWord: 'connected',
  ways: { hosted: null, local: { serverEnabled: true, serverName: 'mailfeed', state: 'on' } }
} as unknown as ConnectorCardModel

const status = () => ({ accounts: [], digest_at: '08:00', quiet_end: '07:00', quiet_start: '22:00', watchable_apps: [] })

afterEach(() => {
  cleanup()
  act(() => setApiRequestConnection(null))
  $awareness.set({})
  requestGatewayForAgent.mockReset()
})

describe('the watch card follows the machine the window is on', () => {
  it("re-reads machine B at once and never shows machine A's notice under B", async () => {
    let answerA!: (value: unknown) => void
    requestGatewayForAgent.mockImplementation(async (...args: unknown[]) =>
      args[2] === 'awareness.watch.set'
        ? new Promise(resolve => (answerA = resolve))
        : status()
    )
    act(() => setApiRequestConnection('machine-a'))

    render(
      <I18nProvider initialLocale="en">
        <WatchCard accounts={[]} canReconnect={false} card={MAILFEED} onReconnect={() => undefined} profile="default" />
      </I18nProvider>
    )
    fireEvent.click(await screen.findByRole('switch', { name: 'Let Hermes watch Mailfeed' }))
    await waitFor(() => expect(answerA).toBeTypeOf('function'))

    // The user picks machine B's agent while A's write is out.
    act(() => setApiRequestConnection('machine-b'))
    await waitFor(() =>
      expect(requestGatewayForAgent.mock.calls.some(call => call[0] === 'machine-b' && call[2] === 'awareness.status')).toBe(
        true
      )
    )
    await act(async () => answerA({ changed: true, key: 'mcp:mailfeed', label: 'mcp:mailfeed', warning: 'A warning', watching: true }))

    expect(screen.queryByText('A warning')).toBeNull()
    expect(requestGatewayForAgent.mock.calls.filter(call => call[2] === 'awareness.watch.set').map(call => call[0])).toEqual([
      'machine-a'
    ])

    // Back on machine A: its own notice is still there to read.
    act(() => setApiRequestConnection('machine-a'))
    expect(await screen.findByText('A warning')).toBeTruthy()
  })

  it("keeps each machine's own notice: A's late answer never replaces or clears B's", async () => {
    let answerA!: (value: unknown) => void
    requestGatewayForAgent.mockImplementation(async (...args: unknown[]) => {
      if (args[2] !== 'awareness.watch.set') {
        return status()
      }

      return args[0] === 'machine-a'
        ? new Promise(resolve => (answerA = resolve))
        : { changed: true, key: 'mcp:mailfeed', label: 'mcp:mailfeed', warning: 'B warning', watching: true }
    })
    act(() => setApiRequestConnection('machine-a'))

    render(
      <I18nProvider initialLocale="en">
        <WatchCard accounts={[]} canReconnect={false} card={MAILFEED} onReconnect={() => undefined} profile="default" />
      </I18nProvider>
    )
    fireEvent.click(await screen.findByRole('switch', { name: 'Let Hermes watch Mailfeed' }))
    await waitFor(() => expect(answerA).toBeTypeOf('function'))

    act(() => setApiRequestConnection('machine-b'))
    fireEvent.click(await screen.findByRole('switch', { name: 'Let Hermes watch Mailfeed' }))
    expect(await screen.findByText('B warning')).toBeTruthy()

    await act(async () => answerA({ changed: true, key: 'mcp:mailfeed', label: 'mcp:mailfeed', warning: 'A warning', watching: true }))

    expect(screen.getByText('B warning')).toBeTruthy()
    expect(screen.queryByText('A warning')).toBeNull()

    act(() => setApiRequestConnection('machine-a'))
    expect(await screen.findByText('A warning')).toBeTruthy()
    expect(screen.queryByText('B warning')).toBeNull()
  })
})
