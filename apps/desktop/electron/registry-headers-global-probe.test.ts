/**
 * A global remote probe may borrow the matching registered machine's gateway headers (#180399):
 * a machine's Cloudflare Access header can live only in its gateway-connections.json entry while
 * connection.json's global remote names the same gateway without headers — the registry's own
 * Test passes (it reads entry.headers) while the global Test remote / Save-and-reconnect probe
 * mints its /api/ws ticket from the empty global headers and fails with 403.
 */
import { describe, expect, it } from 'vitest'

import { matchingRegistryEntry, normalizeRemoteBaseUrl } from './connection-config'

const GATEWAY_URL = 'https://gw.example.test/hermes/'

const registry = (connections: unknown[], primary?: string) => ({ connections, primary })

describe('matchingRegistryEntry', () => {
  it('returns the primary connection on an exactly-equal normalized endpoint', () => {
    const match = matchingRegistryEntry(
      normalizeRemoteBaseUrl(GATEWAY_URL),
      registry([{ id: 'm1', kind: 'remote', url: GATEWAY_URL, headers: { 'CF-Access-Client-Id': 'a' } }], 'm1')
    )
    expect(match?.id).toBe('m1')
  })

  it('prefers the primary over another entry that names the same endpoint', () => {
    const match = matchingRegistryEntry(
      normalizeRemoteBaseUrl(GATEWAY_URL),
      registry(
        [
          { id: 'other', kind: 'remote', url: 'https://gw.example.test/hermes', headers: { h: '0' } },
          { id: 'primary', kind: 'remote', url: 'https://gw.example.test/hermes/', headers: { h: '1' } }
        ],
        'primary'
      )
    )
    expect(match?.id).toBe('primary')
  })

  it('falls back to the single matching entry when the primary is a different machine', () => {
    const match = matchingRegistryEntry(
      normalizeRemoteBaseUrl(GATEWAY_URL),
      registry(
        [
          { id: 'elsewhere', kind: 'remote', url: 'https://other.example.test', headers: { h: 'x' } },
          { id: 'here', kind: 'remote', url: 'https://gw.example.test/hermes', headers: { h: 'y' } }
        ],
        'elsewhere'
      )
    )
    expect(match?.id).toBe('here')
  })

  it('never matches a different base path', () => {
    const match = matchingRegistryEntry(
      normalizeRemoteBaseUrl('https://gw.example.test/hermes'),
      registry([{ id: 'm1', kind: 'remote', url: 'https://gw.example.test/other-gw', headers: { h: '0' } }], 'm1')
    )
    expect(match).toBeNull()
  })

  it('skips local entries and broken URLs instead of throwing', () => {
    const match = matchingRegistryEntry(
      normalizeRemoteBaseUrl(GATEWAY_URL),
      registry([
        { id: 'loc', kind: 'local', url: GATEWAY_URL, headers: { h: '0' } },
        { id: 'broken', kind: 'remote', url: '::not a url::' },
        { id: 'good', kind: 'remote', url: GATEWAY_URL, headers: { h: '1' } }
      ])
    )
    expect(match?.id).toBe('good')
  })

  it('returns null for an empty or malformed registry', () => {
    expect(matchingRegistryEntry(normalizeRemoteBaseUrl(GATEWAY_URL), null)).toBeNull()
    expect(matchingRegistryEntry(normalizeRemoteBaseUrl(GATEWAY_URL), {})).toBeNull()
    expect(matchingRegistryEntry(normalizeRemoteBaseUrl(GATEWAY_URL), registry([], 'x'))).toBeNull()
  })
})
