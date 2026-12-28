// @vitest-environment jsdom
import { GatewayReauthRequiredError } from '@hermes/shared'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $notifications, clearNotifications } from '@/store/notifications'

import { $signedOutMachines, machineSignedIn, offerMachineSignIn } from './machine-sign-in'

const refused = new GatewayReauthRequiredError('The remote Hermes machine uses OAuth, but you are not signed in.')
const login = vi.fn()

beforeEach(() => {
  login.mockReset().mockResolvedValue({ connected: true, ok: true })
  vi.stubGlobal('hermesDesktop', {
    oauthLoginConnectionConfig: login,
    oauthLogoutConnectionConfig: vi.fn(async () => ({ connected: false, ok: true }))
  })
  $connectionsRegistry.set({
    connections: ['team', 'other'].map(id => ({
      authMode: 'oauth' as const,
      id,
      kind: 'remote' as const,
      label: `${id} box`,
      tokenPreview: null,
      tokenSet: false,
      url: `https://${id}.example`
    })),
    primary: 'other',
    secureTokenStorage: true,
    version: 2
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  clearNotifications()
  $signedOutMachines.set({})
  $connectionsRegistry.set(null)
})

it('keeps one notice per machine, whose button signs in to that machine and reconnects it', async () => {
  const reconnect = vi.fn()
  offerMachineSignIn('team', refused, reconnect)
  offerMachineSignIn('team', refused, reconnect)

  expect($notifications.get().map(notice => notice.title)).toEqual(['Signed out of team box'])

  $notifications.get()[0].action?.onClick()
  await vi.waitFor(() => expect(reconnect).toHaveBeenCalledTimes(1), { timeout: 10_000 })
  expect(login).toHaveBeenCalledExactlyOnceWith('https://team.example', {
    authMode: 'oauth',
    connectionId: 'team',
    kind: 'remote'
  })

  machineSignedIn('team')
  expect($notifications.get()).toEqual([])
  expect($signedOutMachines.get()).toEqual({})
})

it('does not reconnect when the sign-in window is closed', async () => {
  const reconnect = vi.fn()
  login.mockResolvedValue({ cancelled: true, connected: false, ok: false })
  offerMachineSignIn('team', refused, reconnect)
  $signedOutMachines.get().team()

  await vi.waitFor(() => expect(login).toHaveBeenCalled(), { timeout: 10_000 })
  await login.mock.results[0].value
  expect(reconnect).not.toHaveBeenCalled()
  expect($signedOutMachines.get().team).toBeTruthy()
})
