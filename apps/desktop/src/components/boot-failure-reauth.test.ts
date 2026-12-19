import { describe, expect, it } from 'vitest'

import type { DesktopConnectionConfig } from '@/global'

import { makeReauthRequiredError, makeUnsignedOauthError } from '../../electron/backend-health'

import {
  deriveProviderShape,
  isRemoteConfig,
  isRemoteReauthError,
  isRemoteReauthFailure,
  shouldApplyPostBootProgressError,
  signInLabel,
  sshFailureMessage
} from './boot-failure-reauth'

function config(overrides: Partial<DesktopConnectionConfig> = {}): DesktopConnectionConfig {
  return {
    envOverride: false,
    mode: 'remote',
    profile: null,
    remoteAuthMode: 'oauth',
    remoteOauthConnected: false,
    remoteTokenPreview: null,
    remoteTokenSet: false,
    secureTokenStorage: true,
    remoteTokenPlainText: false,
    remoteUrl: 'https://box:9119',
    cloudOrg: '',
    sshHost: '',
    sshUser: '',
    sshPort: null,
    sshKeyPath: '',
    sshRemoteHermesPath: '',
    sshRemoteProfile: '',
    ...overrides
  }
}

describe('isRemoteConfig', () => {
  it('true for remote/cloud with a URL, regardless of auth mode or connection', () => {
    expect(isRemoteConfig(config({ remoteAuthMode: 'token', remoteOauthConnected: false }))).toBe(true)
    expect(isRemoteConfig(config({ mode: 'cloud', remoteOauthConnected: true }))).toBe(true)
  })

  it('recognizes SSH as remote recovery without treating it as OAuth reauth', () => {
    const ssh = config({ mode: 'ssh' as never, remoteUrl: '', remoteAuthMode: 'token' }) as DesktopConnectionConfig & {
      sshHost: string
    }

    ssh.sshHost = 'remote-box'

    expect(isRemoteConfig(ssh)).toBe(true)
    expect(isRemoteReauthFailure(ssh, 'SSH authentication failed.')).toBe(false)
  })

  it('false for local, incomplete SSH, a remote with no URL, and nullish', () => {
    expect(isRemoteConfig(config({ mode: 'local' }))).toBe(false)
    expect(isRemoteConfig(config({ mode: 'ssh' as never, remoteUrl: '' }))).toBe(false)
    expect(isRemoteConfig(config({ remoteUrl: '' }))).toBe(false)
    expect(isRemoteConfig(null)).toBe(false)
  })
})

describe('isRemoteReauthFailure', () => {
  it('true for a remote, gated, disconnected gateway with a URL', () => {
    expect(isRemoteReauthFailure(config())).toBe(true)
  })

  it('false when connected and the boot error is not auth-shaped', () => {
    expect(isRemoteReauthFailure(config({ remoteOauthConnected: true }), 'Python exploded')).toBe(false)
  })

  it('true when the indicator reads connected but the boot error is auth-shaped (expired session)', () => {
    expect(
      isRemoteReauthFailure(config({ remoteOauthConnected: true }), 'Your remote gateway session has expired.')
    ).toBe(true)
  })

  it('false for a local gateway', () => {
    expect(isRemoteReauthFailure(config({ mode: 'local' }))).toBe(false)
  })

  it('true for a cloud connection with a lapsed session (cloud resolves to remote oauth)', () => {
    // A 'cloud' connection is a remote oauth backend under the hood (Q6), so a
    // lapsed cloud session is the same reauth failure as a lapsed remote one.
    expect(isRemoteReauthFailure(config({ mode: 'cloud' }))).toBe(true)
  })

  it('false for a connected cloud session', () => {
    expect(isRemoteReauthFailure(config({ mode: 'cloud', remoteOauthConnected: true }))).toBe(false)
  })

  it('false for a token (non-gated) remote gateway', () => {
    expect(isRemoteReauthFailure(config({ remoteAuthMode: 'token' }))).toBe(false)
  })

  it('true for an auth-proxy remote, disconnected or rejected by the proxy', () => {
    expect(isRemoteReauthFailure(config({ remoteAuthMode: 'proxy' }))).toBe(true)
    expect(
      isRemoteReauthFailure(
        config({ remoteAuthMode: 'proxy', remoteOauthConnected: true }),
        '401: Auth proxy sign-in required (HTTP 302).'
      )
    ).toBe(true)
    expect(
      isRemoteReauthFailure(config({ remoteAuthMode: 'proxy', remoteOauthConnected: true }), '401: Unauthorized')
    ).toBe(true)
    expect(
      isRemoteReauthFailure(
        config({ remoteAuthMode: 'proxy', remoteOauthConnected: true }),
        'Auth proxy sign-in required (HTTP 302).'
      )
    ).toBe(true)
    expect(
      isRemoteReauthFailure(config({ remoteAuthMode: 'proxy', remoteOauthConnected: true }), 'Python exploded')
    ).toBe(false)
  })

  it('treats a registry-scoped Auth proxy row with the generic expired-session message as reauth', () => {
    const proxy = config({
      connectionId: 'ks-infra',
      connectionLabel: 'ks-infra',
      remoteAuthMode: 'proxy',
      remoteOauthConnected: true,
      remoteUrl: 'https://ks-infra.example/hermes'
    })

    expect(
      isRemoteReauthFailure(
        proxy,
        "Error invoking remote method 'hermes:connection': Error: Your remote gateway session has expired. Open Settings → Machines and click \"Sign in\" again."
      )
    ).toBe(true)
    expect(
      isRemoteReauthFailure(
        { ...proxy, mode: 'cloud' },
        'Your remote gateway session has expired. Open Settings → Machines and click "Sign in" again.'
      )
    ).toBe(true)
  })

  it('keeps non-proxy OAuth errors that mention a proxy or unauthorized out of proxy reauth', () => {
    for (const error of [
      'Authentication required',
      '401: Unauthorized',
      'HTTP 407 Proxy Authentication Required',
      'Expected JSON from https://box/api/status but the request was redirected (status 302) to https://box/login. ' +
        'This is usually an authentication proxy in front of the gateway; check the saved token and extra gateway headers.'
    ]) {
      expect(
        isRemoteReauthFailure(config({ remoteAuthMode: 'oauth', remoteOauthConnected: true }), error),
        error
      ).toBe(false)
    }
  })

  it('false when there is no remote URL to sign in against', () => {
    expect(isRemoteReauthFailure(config({ remoteUrl: '' }))).toBe(false)
  })

  it('false for null/undefined config', () => {
    expect(isRemoteReauthFailure(null)).toBe(false)
    expect(isRemoteReauthFailure(undefined)).toBe(false)
  })

  it.each(['remote', 'cloud'] as const)(
    'keeps a disconnected %s timeout or transport failure on the retry path',
    mode => {
      for (const error of [
        'Timed out minting the gateway WebSocket URL',
        // What the IPC bridge hands the renderer for a ticket-mint transport
        // fault (electron/connection-config.ts gatewayTicketTransportMessage).
        "Error invoking remote method 'hermes:connection': Error: Could not reach the remote Hermes gateway " +
          'while refreshing its WebSocket ticket. Try reconnecting.',
        'Hermes backend did not become ready: timeout'
      ]) {
        expect(isRemoteReauthFailure(config({ mode }), error), error).toBe(false)
      }
    }
  )

  it.each(['remote', 'cloud'] as const)(
    'still offers sign-in for the not-signed-in and expired %s boot errors',
    mode => {
      for (const error of [
        makeUnsignedOauthError().message,
        `Error invoking remote method 'hermes:connection': Error: ${makeUnsignedOauthError().message}`,
        makeReauthRequiredError().message
      ]) {
        expect(isRemoteReauthFailure(config({ mode }), error), error).toBe(true)
      }
    }
  )
})

describe('isRemoteReauthError', () => {
  it('recognizes auth-shaped boot errors', () => {
    expect(isRemoteReauthError('Your remote gateway session has expired.')).toBe(true)
    expect(isRemoteReauthError('OAuth: please sign in')).toBe(true)
    expect(isRemoteReauthError('Reached the gateway over HTTP, but the app token is invalid.')).toBe(true)
    expect(isRemoteReauthError('401: Auth proxy sign-in required (HTTP 302).')).toBe(true)
    expect(isRemoteReauthError('Auth proxy sign-in required (HTTP 302).')).toBe(true)
    expect(isRemoteReauthError('Authentication required')).toBe(false)
    expect(isRemoteReauthError('401: Unauthorized')).toBe(false)
    expect(
      isRemoteReauthError(
        'Expected JSON from https://box/api/status but the request was redirected (status 302) to https://box/login. ' +
          'This is usually an authentication proxy in front of the gateway; check the saved token and extra gateway headers.'
      )
    ).toBe(false)
  })

  it('ignores non-auth boot errors and nullish', () => {
    expect(isRemoteReauthError('Hermes background process exited during startup.')).toBe(false)
    expect(isRemoteReauthError(null)).toBe(false)
  })
})

describe('signInLabel', () => {
  it('uses the remote-gateway label for auth-proxy reauth', () => {
    expect(
      signInLabel(
        { isPassword: false, providerLabel: 'your identity provider', proxy: true, url: 'https://box:9119' },
        {
          identityProvider: 'your identity provider',
          remoteGateway: 'Sign in to remote gateway',
          withProvider: provider => `Sign in with ${provider}`
        }
      )
    ).toBe('Sign in to remote gateway')
  })
})

describe('shouldApplyPostBootProgressError', () => {
  it('applies only confirmed reauth after a healthy boot — not transient ticket blips', () => {
    expect(shouldApplyPostBootProgressError('Your remote gateway session has expired.')).toBe(true)
    expect(
      shouldApplyPostBootProgressError(
        'Could not reach the remote Hermes gateway while refreshing its WebSocket ticket. Try reconnecting.'
      )
    ).toBe(false)
    expect(shouldApplyPostBootProgressError('Lost connection to the gateway')).toBe(false)
    expect(shouldApplyPostBootProgressError(null)).toBe(false)
  })
})

describe('sshFailureMessage', () => {
  it('localizes SSH failures without changing non-SSH errors', () => {
    const copy = { sshErrAuth: 'localized auth', sshErrUnknown: 'localized unknown' }
    const ssh = config({ mode: 'ssh', sshHost: 'box', remoteUrl: '' })
    expect(sshFailureMessage(ssh, 'SSH authentication failed', copy)).toBe('localized auth')
    expect(sshFailureMessage(ssh, 'unexpected failure', copy)).toBe('localized unknown')
    expect(sshFailureMessage(config(), 'raw remote error', copy)).toBe('raw remote error')
  })
})

describe('deriveProviderShape', () => {
  it('generic copy when there are no providers', () => {
    expect(deriveProviderShape([])).toEqual({ isPassword: false, providerLabel: 'your identity provider' })
    expect(deriveProviderShape(null)).toEqual({ isPassword: false, providerLabel: 'your identity provider' })
  })

  it('password shape when the sole provider supports password', () => {
    expect(
      deriveProviderShape([{ name: 'basic', displayName: 'Username & Password', supportsPassword: true }])
    ).toEqual({ isPassword: true, providerLabel: 'Username & Password' })
  })

  it('OAuth shape when the provider is a redirect IDP', () => {
    expect(deriveProviderShape([{ name: 'nous', displayName: 'Nous Research', supportsPassword: false }])).toEqual({
      isPassword: false,
      providerLabel: 'Nous Research'
    })
  })

  it('mixed deployment keeps generic OAuth copy (not every provider is password)', () => {
    const shape = deriveProviderShape([
      { name: 'basic', displayName: 'Username & Password', supportsPassword: true },
      { name: 'nous', displayName: 'Nous Research', supportsPassword: false }
    ])

    expect(shape.isPassword).toBe(false)
    expect(shape.providerLabel).toBe('Username & Password / Nous Research')
  })

  it('falls back to name when displayName is empty', () => {
    expect(deriveProviderShape([{ name: 'basic', displayName: '', supportsPassword: true }]).providerLabel).toBe(
      'basic'
    )
  })
})
