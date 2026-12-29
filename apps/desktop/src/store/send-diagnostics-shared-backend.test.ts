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
vi.mock('@/store/profile', async () => ({ $activeGatewayProfile: (await import('nanostores')).atom('default') }))

const { closeSecondaryGateways, configureGatewayRegistry, ensureGatewayForProfile, setPrimaryGateway } =
  await import('./gateway')

const { $activeGatewayProfile } = await import('./profile')
const { confirmSendDiagnostics, dismissSendDiagnostics, requestSendDiagnostics } = await import('./send-diagnostics')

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
    onActiveRouteChanged: profile => $activeGatewayProfile.set(profile),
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
