// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { en } from '@/i18n/en'

import { $connectionsRegistry } from './connection-registry-state'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForAgent,
  openGatewayForAgent,
  setPrimaryGateway
} from './gateway'
import { $primaryGatewayRoute } from './gateway-primary-route'
import { gatewayState } from './gateway-registry-state'
import { $proxyReauthPrompt, dismissProxyReauthPrompt } from './proxy-reauth-prompt'

const gatewayMocks = vi.hoisted(() => {
  const instances: { close: ReturnType<typeof vi.fn>; connectionState: string }[] = []

  return {
    connect: vi.fn(async (_wsUrl: string): Promise<void> => undefined),
    instances
  }
})

const { notifyErrorMock } = vi.hoisted(() => ({ notifyErrorMock: vi.fn() }))

vi.mock('@/hermes', () => ({
  setApiRequestConnection: vi.fn(),
  HermesGateway: class {
    connectionState = 'closed'
    close = vi.fn(() => {
      this.connectionState = 'closed'
    })
    connect = async (wsUrl: string): Promise<void> => {
      await gatewayMocks.connect(wsUrl)
      this.connectionState = 'open'
    }
    request = vi.fn(async () => ({}))
    onEvent = vi.fn(() => () => {})
    onRequest = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
    constructor() {
      gatewayMocks.instances.push(this as never)
    }
  }
}))
vi.mock('@/store/session', () => ({
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))
vi.mock('@/store/session-states', () => ({
  reconcileBusyStatesOnReconnect: vi.fn(),
  resetRouteOwnedTileRuntimeBindings: vi.fn(),
  resetTileRuntimeBindings: vi.fn()
}))
vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<any>()),
  notifyError: notifyErrorMock
}))

const registry = (authMode: 'oauth' | 'proxy'): DesktopConnectionsRegistry => ({
  connections: [
    { id: 'local', kind: 'local', label: 'Local', tokenPreview: null, tokenSet: true },
    {
      id: 'ks-infra',
      kind: 'remote',
      label: 'KS Infra',
      url: 'https://ks-infra.example/hermes',
      authMode,
      tokenPreview: null,
      tokenSet: true
    }
  ],
  primary: 'local',
  secureTokenStorage: true,
  version: 2
})

function expiredError(): Error {
  return Object.assign(
    new Error('Your remote gateway session has expired. Open Settings → Machines and click "Sign in" again.'),
    { needsOauthLogin: true }
  )
}

function installDesktop(stub: Record<string, unknown>): void {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = stub
}

beforeEach(() => {
  configureGatewayRegistry({ onEvent: vi.fn() } as never)
  setPrimaryGateway({ connectionState: 'open' } as never, 'default')
  $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
  $connectionsRegistry.set(registry('proxy'))
  $proxyReauthPrompt.set(null)
})

afterEach(() => {
  closeSecondaryGateways()
  gatewayMocks.instances.length = 0
  vi.clearAllMocks()
  $proxyReauthPrompt.set(null)
  $connectionsRegistry.set(null)
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('secondary proxy reauth prompt', () => {
  it('opens the prompt on a failed dial and reopens it on a cached reauth retry', async () => {
    const error = expiredError()
    installDesktop({ getConnectionFor: vi.fn(async () => Promise.reject(error)) })

    await ensureGatewayForAgent('ks-infra', 'default')

    expect($proxyReauthPrompt.get()?.config).toMatchObject({
      connectionId: 'ks-infra',
      connectionLabel: 'KS Infra',
      remoteAuthMode: 'proxy',
      remoteUrl: 'https://ks-infra.example/hermes'
    })
    expect($proxyReauthPrompt.get()?.error).toBe(error.message)

    dismissProxyReauthPrompt()
    expect($proxyReauthPrompt.get()).toBeNull()

    // The parked scope is re-dialed from its cached rejection (e.g. a later open).
    const entry = gatewayState().secondaries.get('conn:ks-infra::default')
    expect(entry).toBeTruthy()
    entry!.wantOpen = true

    await openGatewayForAgent('ks-infra', 'default', { automaticReconnect: true })

    expect($proxyReauthPrompt.get()?.config.connectionId).toBe('ks-infra')
    expect(notifyErrorMock).toHaveBeenCalledWith(error, en.boot.errors.gatewaySignInRequired, {
      action: {
        label: en.boot.errors.signInAgain,
        onClick: expect.any(Function)
      }
    })
  })

  it('opens the prompt on the keeper automaticReconnect dial at startup', async () => {
    const error = expiredError()
    installDesktop({ getConnectionFor: vi.fn(async () => Promise.reject(error)) })

    await openGatewayForAgent('ks-infra', 'default', { automaticReconnect: true })

    expect($proxyReauthPrompt.get()?.config.connectionId).toBe('ks-infra')
    expect(notifyErrorMock).toHaveBeenCalledWith(error, en.boot.errors.gatewaySignInRequired, {
      action: expect.objectContaining({ label: en.boot.errors.signInAgain })
    })
  })

  it('opens the prompt for a message-shaped reauth error without a structured flag', async () => {
    const error = new Error(
      'Your remote gateway session has expired. Open Settings → Machines and click "Sign in" again.'
    )
    installDesktop({ getConnectionFor: vi.fn(async () => Promise.reject(error)) })

    await ensureGatewayForAgent('ks-infra', 'default')

    expect($proxyReauthPrompt.get()?.config.connectionId).toBe('ks-infra')
  })

  it('does not prompt for a non-proxy connection', async () => {
    $connectionsRegistry.set(registry('oauth'))
    installDesktop({ getConnectionFor: vi.fn(async () => Promise.reject(expiredError())) })

    await ensureGatewayForAgent('ks-infra', 'default')

    expect($proxyReauthPrompt.get()).toBeNull()
  })
})
