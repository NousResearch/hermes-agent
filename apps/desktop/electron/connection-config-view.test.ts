import { afterEach, describe, expect, it, vi } from 'vitest'

import { sanitizeConnectionConfig } from './connection-config-view'

function deps(overrides: Partial<Parameters<typeof sanitizeConnectionConfig>[2]> = {}) {
  return {
    decryptSecret: (secret: unknown) =>
      secret && typeof secret === 'object' ? String((secret as { value?: unknown }).value ?? '') : '',
    probeSecureTokenStorage: () => true,
    remoteOauthConnected: vi.fn(async () => true),
    ...overrides
  }
}

const originalRemoteUrl = process.env.HERMES_DESKTOP_REMOTE_URL

afterEach(() => {
  if (originalRemoteUrl === undefined) {
    delete process.env.HERMES_DESKTOP_REMOTE_URL
  } else {
    process.env.HERMES_DESKTOP_REMOTE_URL = originalRemoteUrl
  }
})

describe('sanitizeConnectionConfig', () => {
  it('sanitizes a legacy v1 remote proxy config without leaking token bytes', async () => {
    delete process.env.HERMES_DESKTOP_REMOTE_URL
    const connected = vi.fn(async () => false)
    const view = await sanitizeConnectionConfig(
      {
        mode: 'remote',
        remote: {
          url: 'https://ks-infra.example/hermes',
          authMode: 'proxy',
          token: { encoding: 'plain', value: 'webapp-secret-token' }
        },
        profiles: {}
      },
      null,
      deps({ remoteOauthConnected: connected })
    )

    expect(view).toMatchObject({
      cloudOrg: '',
      envOverride: false,
      launcher: null,
      mode: 'remote',
      profile: null,
      remoteAuthMode: 'proxy',
      remoteOauthConnected: false,
      remoteTokenPlainText: false,
      remoteTokenPreview: '...-token',
      remoteTokenSet: true,
      remoteUrl: 'https://ks-infra.example/hermes',
      secureTokenStorage: true
    })
    expect(JSON.stringify(view)).not.toContain('webapp-secret-token')
    expect(connected).toHaveBeenCalledWith('proxy', 'https://ks-infra.example/hermes')
  })

  it('keeps the per-profile override and ssh fields', async () => {
    delete process.env.HERMES_DESKTOP_REMOTE_URL
    const sshView = await sanitizeConnectionConfig(
      {
        mode: 'ssh',
        remote: {
          mode: 'ssh',
          host: 'dev@box.example',
          port: 2222,
          keyPath: '~/.ssh/id_box',
          remoteHermesPath: '/opt/hermes',
          remoteProfile: 'main'
        },
        profiles: {}
      },
      null,
      deps()
    )

    expect(sshView).toMatchObject({
      mode: 'ssh',
      sshHost: 'box.example',
      sshKeyPath: '~/.ssh/id_box',
      sshPort: 2222,
      sshRemoteHermesPath: '/opt/hermes',
      sshRemoteProfile: 'main',
      sshUser: 'dev'
    })

    const profileView = await sanitizeConnectionConfig(
      {
        mode: 'local',
        remote: {},
        profiles: {
          work: { mode: 'remote', url: 'https://work.example', authMode: 'oauth' }
        }
      },
      'work',
      deps()
    )

    expect(profileView).toMatchObject({
      mode: 'remote',
      profile: 'work',
      remoteAuthMode: 'oauth',
      remoteUrl: 'https://work.example'
    })
  })

  it('keeps the env override remote for the global scope only', async () => {
    process.env.HERMES_DESKTOP_REMOTE_URL = 'https://env.example'
    const connected = vi.fn(async () => false)
    const globalView = await sanitizeConnectionConfig(
      { mode: 'local', remote: { url: 'https://saved.example', authMode: 'proxy' }, profiles: {} },
      null,
      deps({ remoteOauthConnected: connected })
    )

    expect(globalView).toMatchObject({
      envOverride: true,
      mode: 'remote',
      remoteUrl: 'https://env.example'
    })
    expect(connected).toHaveBeenCalledWith('proxy', 'https://env.example')
  })
})
