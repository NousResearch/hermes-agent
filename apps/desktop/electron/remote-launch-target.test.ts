import { describe, expect, it, vi } from 'vitest'

import { availableConnections } from './desktop-remote-route'
import { type RemoteLaunchTargetDeps, resolveRemoteLaunchTarget } from './remote-launch-target'

const baseDeps = {
  config: { mode: 'local', profiles: {} },
  decryptSecret: vi.fn((secret: unknown) => {
    if (secret && typeof secret === 'object' && 'value' in secret) {
      return String((secret as { value: unknown }).value)
    }

    return ''
  }),
  env: {},
  loadNativeTokens: vi.fn(() => null),
  normalizeBaseUrl: (url: string) => url.trim().replace(/\/+$/, ''),
  profile: 'default',
  registry: { connections: [], primary: 'local', revision: 1, version: 2 }
}

describe('resolveRemoteLaunchTarget', () => {
  it('changes SSH identity fingerprint when effective remoteProfile changes (#2)', () => {
    const makeSsh = (remoteProfile?: string) => ({
      connections: [
        {
          host: 'box.example',
          id: 'ssh-1',
          kind: 'ssh',
          port: 2222,
          ...(remoteProfile ? { remoteProfile } : {}),
          user: 'alice'
        }
      ],
      primary: 'ssh-1',
      revision: 1,
      version: 2
    })

    const one = resolveRemoteLaunchTarget({ ...baseDeps, registry: makeSsh('one') })
    const two = resolveRemoteLaunchTarget({ ...baseDeps, registry: makeSsh('two') })
    const fallback = resolveRemoteLaunchTarget({ ...baseDeps, registry: makeSsh() })

    expect(one?.identityFingerprint).toBeTruthy()
    expect(two?.identityFingerprint).toBeTruthy()
    expect(one?.identityFingerprint).not.toBe(two?.identityFingerprint)
    expect(one?.identityFingerprint).not.toBe(fallback?.identityFingerprint)
  })

  it('passes stored static-token envelope unchanged to decryptSecret and keeps env string (#3)', () => {
    const envelope = { encoding: 'plain', value: 'saved-secret-token' }
    const decryptSecret = vi.fn((secret: unknown) =>
      secret && typeof secret === 'object' && (secret as { encoding?: string }).encoding === 'plain'
        ? String((secret as { value?: unknown }).value || '')
        : ''
    )
    const saved = resolveRemoteLaunchTarget({
      ...baseDeps,
      decryptSecret,
      registry: {
        connections: [{ authMode: 'token', id: 'tok-1', kind: 'remote', token: envelope, url: 'https://gw.example/' }],
        primary: 'tok-1',
        revision: 1,
        version: 2
      } as unknown as RemoteLaunchTargetDeps['registry']
    })

    expect(decryptSecret).toHaveBeenCalledWith(envelope)
    expect(saved).not.toBeNull()
    expect(saved?.authMode).toBe('token')
    expect(saved?.identityFingerprint).not.toContain('saved-secret-token')

    decryptSecret.mockClear()
    const envTarget = resolveRemoteLaunchTarget({
      ...baseDeps,
      decryptSecret,
      env: { token: 'env-secret-token', url: 'https://env.example/' }
    })
    expect(decryptSecret).not.toHaveBeenCalled()
    expect(envTarget?.identityFingerprint).toBeTruthy()
    expect(envTarget?.identityFingerprint).not.toContain('env-secret-token')
  })

  it('uses stable identity for Cloud machine passes across renewal and returns null when none exists (#4)', () => {
    const cloudRegistry = {
      connections: [
        { authMode: 'oauth', cloudMachineId: 'm-1', id: 'cloud-1', kind: 'cloud', url: 'https://cloud.example' }
      ],
      primary: 'cloud-1',
      revision: 1,
      version: 2
    }
    const baseToken = {
      expiresAt: 2_000,
      provider: 'hermes-cloud-agent',
      refreshToken: '',
      userId: 'agt-1'
    }

    const first = resolveRemoteLaunchTarget({
      ...baseDeps,
      loadNativeTokens: () => ({
        ...baseToken,
        accessToken: 'bearer-v1',
        machinePassSource: { accountId: 'acct-1', machineId: 'm-1' }
      }),
      registry: cloudRegistry
    })
    const renewed = resolveRemoteLaunchTarget({
      ...baseDeps,
      loadNativeTokens: () => ({
        ...baseToken,
        accessToken: 'bearer-v2',
        machinePassSource: { accountId: 'acct-1', machineId: 'm-1' }
      }),
      registry: cloudRegistry
    })
    const otherAccount = resolveRemoteLaunchTarget({
      ...baseDeps,
      loadNativeTokens: () => ({
        ...baseToken,
        accessToken: 'bearer-v3',
        machinePassSource: { accountId: 'acct-2', machineId: 'm-1' }
      }),
      registry: cloudRegistry
    })
    const portalNoLoginId = resolveRemoteLaunchTarget({
      ...baseDeps,
      loadNativeTokens: () => ({ ...baseToken, accessToken: 'portal-v1', machinePassSource: 'portal' }),
      registry: cloudRegistry
    })
    const bareOauth = resolveRemoteLaunchTarget({
      ...baseDeps,
      loadNativeTokens: () => ({ ...baseToken, accessToken: 'bare-v1', provider: 'oidc' }),
      registry: cloudRegistry
    })
    const loginOauth1 = resolveRemoteLaunchTarget({
      ...baseDeps,
      loadNativeTokens: () => ({ ...baseToken, accessToken: 'oa-v1', loginId: 'login-9', provider: 'oidc' }),
      registry: cloudRegistry
    })
    const loginOauth2 = resolveRemoteLaunchTarget({
      ...baseDeps,
      loadNativeTokens: () => ({ ...baseToken, accessToken: 'oa-v2', loginId: 'login-9', provider: 'oidc' }),
      registry: cloudRegistry
    })

    expect(first?.identityFingerprint).toBeTruthy()
    expect(renewed?.identityFingerprint).toBe(first?.identityFingerprint)
    expect(otherAccount?.identityFingerprint).not.toBe(first?.identityFingerprint)
    expect(portalNoLoginId).toBeNull()
    expect(bareOauth).toBeNull()
    expect(loginOauth1?.identityFingerprint).toBeTruthy()
    expect(loginOauth2?.identityFingerprint).toBe(loginOauth1?.identityFingerprint)
  })

  it('resolves Light last-used remote only when passed the filtered registry from availableConnections (#8)', () => {
    const raw = {
      connections: [
        { id: 'local', kind: 'local' as const, label: 'This device' },
        {
          authMode: 'token' as const,
          id: 'rem-1',
          kind: 'remote' as const,
          label: 'Remote',
          token: { encoding: 'plain', value: 'tok-light' },
          url: 'https://light-rem.example'
        }
      ],
      launchMode: 'last-used' as const,
      lastUsed: 'rem-1',
      primary: 'local',
      revision: 1,
      version: 2 as const
    }
    const filtered = availableConnections(raw)
    expect(resolveRemoteLaunchTarget({ ...baseDeps, registry: raw })).toBeNull()
    // On non-Light test builds availableConnections returns raw unchanged; simulate Light's promoted primary directly.
    const lightFiltered =
      filtered === raw
        ? { ...raw, connections: raw.connections.filter(c => c.kind !== 'local'), primary: 'rem-1' }
        : filtered
    expect(resolveRemoteLaunchTarget({ ...baseDeps, registry: lightFiltered })?.connectionId).toBe('rem-1')
  })

  it('includes per-profile HTTP remoteProfile in fingerprint so a changed mapping rejects the old picture (IeVZi)', () => {
    const mk = (remoteProfile: string) =>
      resolveRemoteLaunchTarget({
        ...baseDeps,
        config: {
          mode: 'local',
          profiles: {
            work: {
              authMode: 'token',
              mode: 'remote',
              remoteProfile,
              token: { encoding: 'plain', value: 'tok' },
              url: 'https://gw.example'
            }
          }
        },
        profile: 'work'
      })
    const a = mk('alpha')
    const b = mk('beta')
    expect(a?.remoteProfile).toBe('alpha')
    expect(b?.remoteProfile).toBe('beta')
    expect(a?.identityFingerprint).not.toBe(b?.identityFingerprint)
  })
})
