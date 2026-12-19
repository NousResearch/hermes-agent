import { describe, expect, test } from 'vitest'

import { buildRemoteBlock } from './connection-remote-block'

const decrypt = (secret: unknown) =>
  secret && typeof secret === 'object' && 'value' in secret ? String((secret as { value?: unknown }).value ?? '') : ''

describe('buildRemoteBlock', () => {
  test('requires a token only for token auth', () => {
    expect(() => buildRemoteBlock(decrypt, 'https://gw.example', 'token', undefined)).toThrow(/token is required/i)
    expect(buildRemoteBlock(decrypt, 'https://gw.example', 'oauth', undefined)).toMatchObject({
      authMode: 'oauth',
      url: 'https://gw.example'
    })
  })

  test('accepts an auth-proxy block without a captured session token', () => {
    expect(buildRemoteBlock(decrypt, 'https://gw.example/', 'proxy', undefined)).toEqual({
      authMode: 'proxy',
      token: undefined,
      url: 'https://gw.example'
    })
  })

  test('keeps the optional captured Hermes Webapp session token for auth-proxy', () => {
    const token = { encoding: 'plain', value: 'webapp-session-token' }

    expect(buildRemoteBlock(decrypt, 'https://gw.example', 'proxy', token)).toMatchObject({
      authMode: 'proxy',
      token,
      url: 'https://gw.example'
    })
  })
})
