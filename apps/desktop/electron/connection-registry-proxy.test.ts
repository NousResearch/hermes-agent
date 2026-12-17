import assert from 'node:assert/strict'

import { describe, test } from 'vitest'

import {
  mergeConnectionInput,
  normalizeConnectionInput,
  normalizeRegistry,
  REGISTRY_VERSION
} from './connection-registry'

function registryWith(connections: any[]) {
  return normalizeRegistry({
    version: REGISTRY_VERSION,
    primary: 'local',
    connections: [{ id: 'local', kind: 'local', label: 'This device' }, ...connections]
  })
}

const PROXY_TOKEN = { encoding: 'plain', value: 'captured-token' }

describe('proxy connection token persistence', () => {
  test('proxy remotes persist their optional token; oauth and cloud drop it', () => {
    const registry = registryWith([])

    const proxy = normalizeConnectionInput(
      { kind: 'remote', label: 'P', url: 'http://p:1', authMode: 'proxy', token: PROXY_TOKEN },
      registry
    )

    assert.equal(proxy.authMode, 'proxy')
    assert.deepEqual(proxy.token, PROXY_TOKEN)

    const proxyNoToken = normalizeConnectionInput(
      { kind: 'remote', label: 'P2', url: 'http://p2:1', authMode: 'proxy' },
      registry
    )

    assert.equal(proxyNoToken.authMode, 'proxy')
    assert.equal(proxyNoToken.token, undefined)

    const oauth = normalizeConnectionInput(
      { kind: 'remote', label: 'B', url: 'http://b:1', authMode: 'oauth', token: PROXY_TOKEN },
      registry
    )
    const cloud = normalizeConnectionInput(
      { kind: 'cloud', label: 'C', url: 'http://c:1', token: PROXY_TOKEN },
      registry
    )

    assert.equal(oauth.authMode, 'oauth')
    assert.equal(oauth.token, undefined)
    assert.equal(cloud.authMode, 'oauth')
    assert.equal(cloud.token, undefined)
  })

  test('proxy inheritance keeps a captured token only for the same proxy URL and authMode', () => {
    const existing = {
      id: 'proxy-captured',
      kind: 'remote' as const,
      label: 'Proxy captured',
      url: 'https://captured.example/hermes',
      authMode: 'proxy' as const,
      token: PROXY_TOKEN
    }
    const registry = registryWith([existing])

    const renamed = normalizeConnectionInput(
      mergeConnectionInput({ id: 'proxy-captured', kind: 'remote', label: 'Renamed' }, existing),
      registry
    )

    assert.deepEqual(renamed.token, PROXY_TOKEN)

    const moved = normalizeConnectionInput(
      mergeConnectionInput(
        { id: 'proxy-captured', kind: 'remote', label: 'Renamed', url: 'https://moved.example/hermes' },
        existing
      ),
      registry
    )

    assert.equal(moved.authMode, 'proxy')
    assert.equal(moved.token, undefined)

    const explicit = normalizeConnectionInput(
      mergeConnectionInput(
        {
          id: 'proxy-captured',
          kind: 'remote',
          label: 'Renamed',
          token: { encoding: 'plain', value: 'fresh-token' }
        },
        existing
      ),
      registry
    )

    assert.deepEqual(explicit.token, { encoding: 'plain', value: 'fresh-token' })

    const directNormalize = normalizeConnectionInput(
      {
        id: 'proxy-captured',
        kind: 'remote',
        label: 'Renamed',
        url: 'https://captured.example/hermes',
        authMode: 'proxy'
      },
      registry
    )

    assert.deepEqual(directNormalize.token, PROXY_TOKEN)
  })

  test.each([
    [
      'token -> proxy',
      { id: 'tok', kind: 'remote' as const, label: 'Tok', url: 'https://gw.example', authMode: 'token' as const, token: PROXY_TOKEN },
      { id: 'tok', kind: 'remote' as const, label: 'Tok', authMode: 'proxy' }
    ],
    [
      'oauth -> proxy',
      { id: 'oau', kind: 'remote' as const, label: 'Oau', url: 'https://gw.example', authMode: 'oauth' as const },
      { id: 'oau', kind: 'remote' as const, label: 'Oau', authMode: 'proxy' }
    ]
  ])('switching %s starts without a stale token', (_name, existing, input) => {
    const registry = registryWith([existing])
    const entry = normalizeConnectionInput(mergeConnectionInput(input, existing), registry)

    assert.equal(entry.authMode, 'proxy')
    assert.equal(entry.token, undefined)
  })

  test('a stored proxy entry keeps its authMode and optional token through normalizeRegistry', () => {
    const registry = normalizeRegistry({
      version: REGISTRY_VERSION,
      primary: 'local',
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        {
          id: 'proxy-token',
          kind: 'remote',
          label: 'Proxy with token',
          url: 'https://proxy.example',
          authMode: 'proxy',
          token: PROXY_TOKEN
        },
        {
          id: 'proxy-bare',
          kind: 'remote',
          label: 'Proxy bare',
          url: 'https://bare.example',
          authMode: 'proxy'
        }
      ]
    })
    const byId = Object.fromEntries(registry.connections.map(c => [c.id, c]))

    assert.equal(byId['proxy-token'].authMode, 'proxy')
    assert.deepEqual(byId['proxy-token'].token, PROXY_TOKEN)
    assert.equal(byId['proxy-bare'].authMode, 'proxy')
    assert.equal(byId['proxy-bare'].token, undefined)
  })
})
