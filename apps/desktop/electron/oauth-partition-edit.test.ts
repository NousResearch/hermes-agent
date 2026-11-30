import { describe, expect, it } from 'vitest'

import { LEGACY_OAUTH_PARTITION, resolveOauthPartition } from './oauth-partition'

// Editing a SAVED connection to add an SSH tunnel and signing in before Save:
// the registry still holds the old, tunnel-less entry, but the jar the login
// writes must be the jar the saved (tunnelled) connection reads afterwards.
const url = 'http://127.0.0.1:9119'
const tunnelUrl = 'http://127.0.0.1:41733'
const tunnel = { sshTunnel: { host: 'alice@gw-host' } }
const entry = (extra: Record<string, unknown> = {}) => ({ id: 'gw', kind: 'remote', url, authMode: 'oauth', ...extra })
const login = { connectionId: 'gw', pendingAuthMode: 'oauth', pendingKind: 'remote', pendingSshTunnel: true }

describe('sign-in while adding a tunnel to a saved connection', () => {
  it.each([
    ['the primary', 'gw', {}],
    ['a token-auth entry switched to Sign in', 'other', { authMode: 'token' }],
    ['a non-primary sign-in entry', 'other', {}]
  ])('writes the jar the tunnelled entry reads for %s', (_name, primary, saved) => {
    const before = { primary, connections: [entry(saved)] }
    const after = { primary, connections: [entry({ ...saved, authMode: 'oauth', ...tunnel })] }

    const written = resolveOauthPartition(tunnelUrl, { ...login, registry: before })
    const read = resolveOauthPartition(tunnelUrl, { connectionId: 'gw', registry: after })

    expect(written).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(written).toBe(read)
  })

  it('ignores the old direct URL being the v1 remote once the draft rides a tunnel', () => {
    const old = 'http://203.0.113.7:8643'
    const before = { primary: 'other', connections: [entry({ url: old })] }
    const after = { primary: 'other', connections: [entry({ url: 'http://127.0.0.1:8643', ...tunnel })] }

    const written = resolveOauthPartition(tunnelUrl, { ...login, registry: before, v1RemoteUrl: old })
    const read = resolveOauthPartition(tunnelUrl, { connectionId: 'gw', registry: after, v1RemoteUrl: old })

    expect(written).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(written).toBe(read)
  })

  it('keeps a direct (no tunnel) primary sign-in on the shared jar', () => {
    const registry = { primary: 'gw', connections: [entry()] }

    expect(resolveOauthPartition(url, { ...login, pendingSshTunnel: false, registry })).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('never grants a private jar to a draft that is not a cookie-auth remote', () => {
    const registry = { primary: 'gw', connections: [entry({ authMode: 'token' })] }

    expect(resolveOauthPartition(tunnelUrl, { ...login, pendingAuthMode: 'token', registry })).toBe(
      LEGACY_OAUTH_PARTITION
    )
  })
})
