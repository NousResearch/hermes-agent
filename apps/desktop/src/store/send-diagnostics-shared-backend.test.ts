// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'

// One backend serves every profile on the primary socket. That socket keeps the
// launch profile as its own while the window shows another one, so the upload
// must follow the window. Real gateway routing, only the transport is a stub.
vi.mock('@/hermes', () => ({ setApiRequestConnection: vi.fn(), HermesGateway: class {} }))
vi.mock('@/store/session', () => ({
  setComposerSelectionOwner: vi.fn(),
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))

const {
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForProfile,
  requestGatewayForProfile,
  setPrimaryGateway
} = await import('./gateway')

const { setApiRequestProfile } = await import('@/api/client')
const { $sendDiagnostics, confirmSendDiagnostics, dismissSendDiagnostics, requestSendDiagnostics } =
  await import('./send-diagnostics')

afterEach(() => {
  dismissSendDiagnostics()
  closeSecondaryGateways()
  vi.unstubAllGlobals()
})

it('uploads the logs of the profile on screen when it shares the primary socket', async () => {
  const request = vi.fn(async () => ({ ok: true, upload_id: 'u1', view_url: 'https://nas.example/view/u1' }))

  const descriptor = (profile: string) =>
    ({ mode: 'local', profile, registryScoped: true, sharedPrimary: true }) as HermesConnection

  vi.stubGlobal('hermesDesktop', { getConnection: vi.fn(async (profile: string) => descriptor(profile)) })
  configureGatewayRegistry({
    onActiveConnectionChanged: vi.fn(),
    // store/profile's mirror of the profile on screen into the request scope.
    onActiveRouteChanged: setApiRequestProfile,
    onEvent: vi.fn(),
    primaryConnection: () => descriptor('default')
  })
  setPrimaryGateway({ connectionState: 'open', request } as never, 'default')

  await ensureGatewayForProfile('work')
  requestSendDiagnostics('crash')
  await ensureGatewayForProfile('default')
  await confirmSendDiagnostics()

  expect(request).toHaveBeenCalledOnce()
  expect(request.mock.calls[0]).toEqual(
    expect.arrayContaining(['diagnostics.share_nous', expect.objectContaining({ profile: 'work' })])
  )
})

it('uploads at once on a click, inside the cooldown a failed background lookup opened', async () => {
  const request = vi.fn(async () => ({ ok: true, view_url: 'https://nas.example/view/u2' }))
  const getConnection = vi.fn().mockRejectedValueOnce(new Error('gateway is booting'))
  getConnection.mockImplementation(async (profile: string) => ({ mode: 'remote', profile, sharedPrimary: true }))

  vi.stubGlobal('hermesDesktop', { getConnection })
  configureGatewayRegistry({ onEvent: vi.fn() })
  setPrimaryGateway({ connectionState: 'open', request } as never, 'default')

  await expect(requestGatewayForProfile('research', 'session.list')).rejects.toThrow('gateway is booting')
  await expect(requestGatewayForProfile('research', 'session.list')).rejects.toThrow('reconnecting')

  requestSendDiagnostics('crash', { owner: { connectionId: null, profile: 'research' } })
  await confirmSendDiagnostics()

  expect($sendDiagnostics.get()).toMatchObject({ phase: 'done', result: { viewUrl: 'https://nas.example/view/u2' } })
  expect(request).toHaveBeenCalledOnce()
})
