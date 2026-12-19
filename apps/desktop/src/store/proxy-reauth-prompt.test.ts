// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection } from '@/global'
import { translateNow } from '@/i18n'
import { en } from '@/i18n/en'

import { $connectionsRegistry } from './connection-registry-state'
import {
  $proxyReauthPrompt,
  dismissProxyReauthPrompt,
  notifySecondaryReauth,
  promptProxyReauth,
  proxyReauthConfigFor
} from './proxy-reauth-prompt'

const { notifyErrorMock } = vi.hoisted(() => ({ notifyErrorMock: vi.fn() }))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<any>()),
  notifyError: notifyErrorMock
}))

const expiredError = new Error(
  'Error invoking remote method \'hermes:connection\': Error: Your remote gateway session has expired. Open Settings → Machines and click "Sign in" again.'
)

function row(overrides: Partial<DesktopRegistryConnection> = {}): DesktopRegistryConnection {
  return {
    id: 'ks-infra',
    kind: 'remote',
    label: 'KS Infra',
    url: 'https://gateway.example/hermes',
    authMode: 'proxy',
    tokenPreview: null,
    tokenSet: true,
    ...overrides
  }
}

function registry(connections: DesktopRegistryConnection[]): DesktopConnectionsRegistry {
  return { connections, primary: 'local', secureTokenStorage: true, version: 2 }
}

beforeEach(() => {
  vi.clearAllMocks()
  $proxyReauthPrompt.set(null)
  $connectionsRegistry.set(null)
})

afterEach(() => {
  $proxyReauthPrompt.set(null)
  $connectionsRegistry.set(null)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

describe('promptProxyReauth', () => {
  it('sets the prompt with a renderer connection config for a proxy row', () => {
    $connectionsRegistry.set(registry([row()]))

    promptProxyReauth(expiredError, 'ks-infra')

    const prompt = $proxyReauthPrompt.get()

    expect(prompt?.error).toBe(expiredError.message)
    expect(prompt?.config).toMatchObject({
      cloudOrg: '',
      connectionId: 'ks-infra',
      connectionLabel: 'KS Infra',
      envOverride: false,
      mode: 'remote',
      profile: null,
      remoteAuthMode: 'proxy',
      remoteOauthConnected: false,
      remoteTokenSet: true,
      remoteUrl: 'https://gateway.example/hermes',
      sshPort: null
    })
    expect(proxyReauthConfigFor('ks-infra')).toEqual(prompt?.config)
  })

  it('maps a cloud proxy row to cloud mode with its org', () => {
    $connectionsRegistry.set(registry([row({ kind: 'cloud', org: 'nous', url: 'https://cloud.example/agent' })]))

    promptProxyReauth('Your remote gateway session has expired.', 'ks-infra')

    expect($proxyReauthPrompt.get()?.config).toMatchObject({
      cloudOrg: 'nous',
      mode: 'cloud',
      remoteAuthMode: 'proxy',
      remoteUrl: 'https://cloud.example/agent'
    })
  })

  it('accepts structured reauth flags and proxy rejection copy', () => {
    $connectionsRegistry.set(registry([row()]))

    promptProxyReauth(Object.assign(new Error('denied'), { needsOauthLogin: true }), 'ks-infra')
    expect($proxyReauthPrompt.get()?.error).toBe('denied')

    dismissProxyReauthPrompt()
    promptProxyReauth('401: Auth proxy sign-in required (HTTP 302).', 'ks-infra')
    expect($proxyReauthPrompt.get()?.error).toBe('401: Auth proxy sign-in required (HTTP 302).')
  })

  it('ignores non-proxy rows and non-reauth errors', () => {
    $connectionsRegistry.set(
      registry([
        row(),
        row({ id: 'oauth', authMode: 'oauth' }),
        row({ id: 'token', authMode: 'token' }),
        row({ id: 'no-url', url: undefined }),
        row({ id: 'local', kind: 'local', label: 'Local' })
      ])
    )

    for (const id of ['oauth', 'token', 'no-url', 'local']) {
      promptProxyReauth(expiredError, id)
      expect($proxyReauthPrompt.get(), id).toBeNull()
    }

    promptProxyReauth(new Error('Python exploded'), 'ks-infra')
    expect($proxyReauthPrompt.get()).toBeNull()

    promptProxyReauth(new Error('Timed out minting the gateway WebSocket URL'), 'ks-infra')
    expect($proxyReauthPrompt.get()).toBeNull()
  })

  it('is a quiet no-op when the registry row is unavailable', () => {
    $connectionsRegistry.set(registry([row({ id: 'other' })]))

    expect(() => promptProxyReauth(expiredError, 'ks-infra')).not.toThrow()
    expect($proxyReauthPrompt.get()).toBeNull()

    $connectionsRegistry.set(null)
    expect(() => promptProxyReauth(expiredError, 'ks-infra')).not.toThrow()
    expect($proxyReauthPrompt.get()).toBeNull()
    expect(() => promptProxyReauth(expiredError, null)).not.toThrow()
  })

  it('resolves the row through the window bridge when the registry cache is not loaded yet', async () => {
    const list = vi.fn(async () => registry([row()]))
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { connections: { list } }

    promptProxyReauth(expiredError, 'ks-infra')
    expect($proxyReauthPrompt.get()).toBeNull()

    await vi.waitFor(() => expect($proxyReauthPrompt.get()?.config.connectionId).toBe('ks-infra'))
    expect(list).toHaveBeenCalledTimes(1)
    expect($proxyReauthPrompt.get()?.error).toBe(expiredError.message)
  })

  it('replaces an existing prompt and reopens after dismissal', () => {
    $connectionsRegistry.set(registry([row()]))

    promptProxyReauth(expiredError, 'ks-infra')
    const first = $proxyReauthPrompt.get()
    expect(first).not.toBeNull()

    promptProxyReauth(expiredError, 'ks-infra')
    expect($proxyReauthPrompt.get()).not.toBe(first)

    dismissProxyReauthPrompt()
    expect($proxyReauthPrompt.get()).toBeNull()

    promptProxyReauth(expiredError, 'ks-infra')
    expect($proxyReauthPrompt.get()?.config.connectionId).toBe('ks-infra')
  })
})

describe('notifySecondaryReauth', () => {
  it('offers one-click fast sign-in for a proxy row', () => {
    $connectionsRegistry.set(registry([row()]))
    const error = Object.assign(new Error('expired'), { needsOauthLogin: true })

    notifySecondaryReauth(error, 'ks-infra')

    expect(notifyErrorMock).toHaveBeenCalledExactlyOnceWith(error, en.boot.errors.gatewaySignInRequired, {
      action: {
        label: en.boot.errors.signInAgain,
        onClick: expect.any(Function)
      }
    })
  })

  it('keeps the Settings action for non-proxy connections', () => {
    $connectionsRegistry.set(registry([row({ authMode: 'oauth' })]))
    const error = Object.assign(new Error('expired'), { needsOauthLogin: true })

    notifySecondaryReauth(error, 'ks-infra')

    expect(notifyErrorMock).toHaveBeenCalledExactlyOnceWith(error, en.boot.errors.gatewaySignInRequired, {
      action: expect.objectContaining({ label: translateNow('notifications.actions.openGateways') })
    })
  })
})
