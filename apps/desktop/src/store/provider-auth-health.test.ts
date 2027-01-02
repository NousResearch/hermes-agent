// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import * as gateway from '@/store/gateway'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $desktopOnboarding, closeManualOnboarding } from '@/store/onboarding'
import { setConnection } from '@/store/session'

import {
  handleProviderAuthChanged,
  hydrateProviderAuthHealth,
  resetProviderAuthHealthForTests
} from './provider-auth-health'

const row = { authMode: 'token' as const, tokenPreview: null, tokenSet: false, url: '' }
const local = { ...row, id: 'local', kind: 'local' as const, label: 'This device' }
const studio = { ...row, id: 'studio', kind: 'ssh' as const, label: 'Studio box' }

const machines = (...connections: (typeof local | typeof studio)[]) =>
  $connectionsRegistry.set({ connections, primary: 'local', secureTokenStorage: true, version: 2 })

const expire = (connectionId: null | string, profile?: string) =>
  handleProviderAuthChanged(
    {
      checked_at: Date.now() / 1000,
      cli_command: 'hermes auth add anthropic',
      profile,
      provider: 'anthropic',
      provider_label: 'Anthropic',
      reason: 'expired_no_refresh',
      status: 'stale'
    },
    connectionId
  )

const titles = () =>
  $notifications
    .get()
    .map(toast => toast.title)
    .sort()

beforeEach(() => setConnection({ connectionId: 'local', mode: 'local' } as never))

afterEach(() => {
  resetProviderAuthHealthForTests()
  clearNotifications()
  $connectionsRegistry.set(null)
  setConnection(null)
})

it('withdraws the only borrowed warning when a named agent missed sign-out while disconnected', async () => {
  const stale = { checked_at: 1, cli_command: '', provider: 'nous', provider_label: 'Nous Portal', status: 'stale' }
  const request = vi
    .fn()
    .mockResolvedValueOnce({ providers: [stale] })
    .mockResolvedValue({ providers: [] })
  const route = vi
    .spyOn(gateway, 'gatewayRouteState')
    .mockReturnValue({ gateway: { request } as never, key: 'work', open: true })
  try {
    await hydrateProviderAuthHealth('work', 'studio')
    expect($notifications.get().map(item => item.id)).toEqual(['provider-auth:studio:default:nous'])
    await hydrateProviderAuthHealth('work', 'studio')
    expect($notifications.get()).toHaveLength(0)
  } finally {
    route.mockRestore()
  }
})

it('says whose login expired when several agents or machines could own it', () => {
  machines(local, studio)
  expire(null)
  expire('studio')
  expire('studio', 'research')

  expect(titles()).toEqual([
    'Anthropic sign-in expired · Hermes (Studio box)',
    'Anthropic sign-in expired · Hermes (This device)',
    'Anthropic sign-in expired · research (Studio box)'
  ].sort())
})

it('signs in on the machine its title names, also after the window moved to another one', async () => {
  machines(local, studio)
  expire(null, 'research')
  setConnection({ connectionId: 'studio', mode: 'remote' } as never)
  setApiRequestConnection('studio')
  $notifications.get()[0]?.action?.onClick()

  await vi.waitFor(() =>
    expect($desktopOnboarding.get().targetScope).toEqual({ connectionId: 'local', profile: 'research' })
  )
  closeManualOnboarding()
  setApiRequestConnection(null)
})

it('adds nothing when there is only one login it could be', () => {
  machines(local)
  expire(null)

  expect(titles()).toEqual(['Anthropic sign-in expired'])
})

it('offers Refresh only when it can clear the stale login', () => {
  machines(local)
  expire(null)

  const [terminal] = $notifications.get()

  expect(terminal?.secondaryAction).toBeUndefined()
  expect(terminal?.action?.label).toBe('Sign in')
  expect(terminal?.message).toBe('Anthropic sign-in expired. Sign in again.')

  handleProviderAuthChanged(
    {
      checked_at: Date.now() / 1000,
      cli_command: 'hermes auth add anthropic',
      provider: 'anthropic',
      provider_label: 'Anthropic',
      reason: 'probe_unreachable',
      status: 'stale'
    },
    null
  )

  expect($notifications.get().find(toast => toast.title === 'Anthropic verification unavailable')?.secondaryAction?.label).toBe(
    'Refresh'
  )
})
