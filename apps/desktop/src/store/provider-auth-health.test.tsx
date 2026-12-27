import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { NotificationStack } from '@/components/notifications'
import { stubResizeObserver } from '@/test/jsdom'

import { $connectionsRegistry } from './connection-registry-state'
import { clearNotifications } from './notifications'
import { hydrateProviderAuthHealth, resetProviderAuthHealthForTests } from './provider-auth-health'

const { refresh, signIn, status } = vi.hoisted(() => ({ refresh: vi.fn(), signIn: vi.fn(), status: vi.fn() }))

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  gatewayRouteState: () => ({ gateway: { request: status } }),
  requestGatewayForAgent: refresh
}))
vi.mock('@/store/onboarding', () => ({ startManualProviderOAuth: signIn }))

const stale = {
  checked_at: 1,
  cli_command: '',
  profile: 'work',
  provider: 'openai-codex',
  provider_label: 'Codex',
  reason: 'refresh_rejected',
  status: 'stale'
}
const healthy = { ...stale, checked_at: 2, reason: null, status: 'healthy' }
const registry = $connectionsRegistry.get()

beforeAll(stubResizeObserver)

async function showWarning(label = 'Studio', profile = 'work') {
  $connectionsRegistry.set({
    connections: [{ id: 'lab', kind: 'remote', label, tokenPreview: null, tokenSet: false }],
    primary: 'lab',
    secureTokenStorage: true,
    version: 2
  })
  status.mockResolvedValueOnce({ providers: [{ ...stale, profile }] })
  await hydrateProviderAuthHealth(profile, 'lab')
  render(<NotificationStack />)
}

afterEach(() => {
  cleanup()
  resetProviderAuthHealthForTests()
  clearNotifications()
  $connectionsRegistry.set(registry)
  vi.resetAllMocks()
})

it.each([
  { connection: 'lab', profile: undefined, scope: 'another profile' },
  { connection: 'other', profile: 'work', scope: 'the same profile name on another connection' }
])('does not replay a sign-in prompt when $scope reconnects', async ({ connection, profile }) => {
  await showWarning()
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
  await waitFor(() => expect(signIn).toHaveBeenCalledWith('openai-codex', { connectionId: 'lab', profile: 'work' }))
  await waitFor(() => expect(screen.queryByText('Codex sign-in expired')).toBeNull())

  status.mockResolvedValue({ providers: [{ ...healthy, profile }] })
  await act(() => hydrateProviderAuthHealth(profile, connection))
  expect(screen.queryByText('Codex sign-in expired')).toBeNull()

  // The owning gateway can still report a real rejection. Only an explicit dismissal silences it.
  status.mockResolvedValue({ providers: [{ ...stale, checked_at: 3 }] })
  await act(() => hydrateProviderAuthHealth('work', 'lab'))
  expect(screen.getByText('Codex sign-in expired')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: /Dismiss/ }))
  await waitFor(() => expect(screen.queryByText('Codex sign-in expired')).toBeNull())
  await act(() => hydrateProviderAuthHealth('work', 'lab'))
  expect(screen.queryByText('Codex sign-in expired')).toBeNull()
})

it('identifies and refreshes the affected profile on its own connection', async () => {
  await showWarning()
  status.mockResolvedValue({ providers: [{ ...healthy, profile: null }] })
  await act(() => hydrateProviderAuthHealth(undefined, 'lab'))
  await act(() => hydrateProviderAuthHealth(undefined, 'lab'))
  expect(screen.getByText('work · Studio')).toBeTruthy()
  refresh.mockResolvedValue({ health: healthy })
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
  await waitFor(() =>
    expect(refresh).toHaveBeenCalledWith('lab', 'work', 'provider.auth.refresh', {
      profile: 'work',
      provider: 'openai-codex'
    })
  )
  await waitFor(() => expect(screen.queryByText('Codex sign-in expired')).toBeNull())
  expect(screen.getByText('Codex reconnected.')).toBeTruthy()
  expect(screen.getByText('work · Studio')).toBeTruthy()
})

it('uses the default agent name without exposing a raw host as the machine name', async () => {
  await showWarning('192.0.2.1', 'default')
  expect(screen.getByText('Hermes')).toBeTruthy()
  expect(screen.queryByText(/192\.0\.2\.1/)).toBeNull()
})
