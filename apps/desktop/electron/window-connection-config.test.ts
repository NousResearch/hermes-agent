import { describe, expect, it, vi } from 'vitest'

import type { RegistryConnection } from './connection-registry'
import { registryWindowConnectionConfig } from './window-connection-config'

function deps(overrides: Partial<Parameters<typeof registryWindowConnectionConfig>[2]> = {}) {
  return {
    decryptSecret: (secret: unknown) =>
      secret && typeof secret === 'object' ? String((secret as { value?: unknown }).value ?? '') : '',
    probeSecureTokenStorage: () => true,
    remoteOauthConnected: vi.fn(async () => true),
    ...overrides
  }
}

function registry(connections: RegistryConnection[]) {
  return { connections }
}

describe('registryWindowConnectionConfig', () => {
  it('describes a registry-scoped remote Auth proxy row for the renderer', async () => {
    const probe = vi.fn(() => true)
    const connected = vi.fn(async () => false)

    const config = await registryWindowConnectionConfig(
      { connectionId: 'ks-infra', profile: 'work', registryScoped: true },
      registry([
        { id: 'local', kind: 'local', label: 'This device' },
        {
          id: 'ks-infra',
          kind: 'remote',
          label: 'ks-infra',
          url: 'https://gateway.example/hermes',
          authMode: 'proxy',
          token: { encoding: 'plain', value: 'webapp-secret-token' }
        }
      ]),
      deps({ probeSecureTokenStorage: probe, remoteOauthConnected: connected })
    )

    expect(config).toMatchObject({
      cloudOrg: '',
      connectionId: 'ks-infra',
      connectionLabel: 'ks-infra',
      envOverride: false,
      launcher: null,
      mode: 'remote',
      profile: 'work',
      remoteAuthMode: 'proxy',
      remoteOauthConnected: false,
      remoteTokenPlainText: false,
      remoteTokenPreview: '...-token',
      remoteTokenSet: true,
      remoteUrl: 'https://gateway.example/hermes',
      secureTokenStorage: true,
      sshHost: '',
      sshUser: '',
      sshPort: null
    })
    expect(JSON.stringify(config)).not.toContain('webapp-secret-token')
    expect(probe).toHaveBeenCalledTimes(1)
    expect(connected).toHaveBeenCalledWith('proxy', 'https://gateway.example/hermes')
  })

  it('reports plain-text token storage only on a keyring-less opt-in install', async () => {
    const config = await registryWindowConnectionConfig(
      { connectionId: 'ks-infra', profile: undefined, registryScoped: true },
      registry([
        {
          id: 'ks-infra',
          kind: 'remote',
          label: 'ks-infra',
          url: 'https://gateway.example',
          authMode: 'proxy',
          token: { encoding: 'plain', value: 'plain-token-value' }
        }
      ]),
      deps({ probeSecureTokenStorage: () => false })
    )

    expect(config).toMatchObject({
      connectionId: 'ks-infra',
      profile: null,
      remoteTokenPlainText: true,
      secureTokenStorage: false
    })
  })

  it('shapes cloud rows with mode cloud and their saved org', async () => {
    const config = await registryWindowConnectionConfig(
      { connectionId: 'agent', profile: 'default', registryScoped: true },
      registry([
        {
          id: 'agent',
          kind: 'cloud',
          label: 'Work agent',
          url: 'https://agent-1.agents.nousresearch.com',
          authMode: 'oauth',
          org: 'acme'
        }
      ]),
      deps({ remoteOauthConnected: vi.fn(async () => true) })
    )

    expect(config).toMatchObject({
      cloudOrg: 'acme',
      connectionId: 'agent',
      connectionLabel: 'Work agent',
      mode: 'cloud',
      remoteAuthMode: 'oauth',
      remoteOauthConnected: true,
      remoteUrl: 'https://agent-1.agents.nousresearch.com'
    })
  })

  it('shapes ssh rows with their normalized ssh fields', async () => {
    const connected = vi.fn(async () => false)
    const config = await registryWindowConnectionConfig(
      { connectionId: 'box', profile: 'default', registryScoped: true },
      registry([
        {
          id: 'box',
          kind: 'ssh',
          label: 'Box',
          host: 'dev@box.example',
          port: 2222,
          keyPath: '~/.ssh/id_box',
          remoteHermesPath: '/opt/hermes',
          remoteProfile: 'main'
        }
      ]),
      deps({ remoteOauthConnected: connected })
    )

    expect(config).toMatchObject({
      connectionId: 'box',
      connectionLabel: 'Box',
      mode: 'ssh',
      remoteAuthMode: 'token',
      remoteUrl: '',
      sshHost: 'box.example',
      sshKeyPath: '~/.ssh/id_box',
      sshPort: 2222,
      sshRemoteHermesPath: '/opt/hermes',
      sshRemoteProfile: 'main',
      sshUser: 'dev'
    })
    expect(connected).toHaveBeenCalledWith('token', '')
  })

  it('returns null for a legacy route, a local row, or an unknown connection', async () => {
    const rows = registry([
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'ks-infra', kind: 'remote', label: 'ks-infra', url: 'https://gw.example', authMode: 'proxy' }
    ])

    await expect(
      registryWindowConnectionConfig({ connectionId: null, profile: 'default', registryScoped: false }, rows, deps())
    ).resolves.toBeNull()
    await expect(
      registryWindowConnectionConfig({ connectionId: 'ks-infra', profile: 'default', registryScoped: true }, rows, deps())
    ).resolves.not.toBeNull()
    await expect(
      registryWindowConnectionConfig({ connectionId: 'local', profile: 'default', registryScoped: true }, rows, deps())
    ).resolves.toBeNull()
    await expect(
      registryWindowConnectionConfig(
        { connectionId: 'missing', profile: 'default', registryScoped: true },
        rows,
        deps()
      )
    ).resolves.toBeNull()
    await expect(registryWindowConnectionConfig(null, rows, deps())).resolves.toBeNull()
  })
})
