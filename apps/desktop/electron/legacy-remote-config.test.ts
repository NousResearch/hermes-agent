import { describe, expect, it } from 'vitest'

import { normalizeRegistry } from './connection-registry'
import {
  legacyRemoteDraftSource,
  legacyRemoteTunnelFields,
  legacyRemoteTunnelFieldsForMode,
  pendingOauthLogin
} from './legacy-remote-config'

describe('legacy Remote gateway tunnel config', () => {
  it('inherits, replaces, and explicitly clears a saved tunnel', () => {
    const url = 'http://127.0.0.1:9119'
    const saved = { host: 'alice@gw-host' }

    expect(legacyRemoteTunnelFields('remote', url, undefined, saved)).toEqual({ sshTunnel: saved })
    expect(legacyRemoteTunnelFields('remote', url, { host: 'alice@other-host' }, saved)).toEqual({
      sshTunnel: { host: 'alice@other-host' }
    })
    expect(legacyRemoteTunnelFields('remote', url, null, saved)).toEqual({})
  })

  it('rejects a tunnel on Cloud', () => {
    expect(() => legacyRemoteTunnelFields('cloud', 'https://cloud.example.com', { host: 'alice@gw-host' })).toThrow(
      /Remote gateway/
    )
  })

  it('rejects an explicit tunnel on the Cloud save path and ignores a saved one on other modes', () => {
    const tunnel = { host: 'alice@gw-host' }

    expect(() => legacyRemoteTunnelFieldsForMode('cloud', 'https://cloud.example.com', tunnel)).toThrow(
      /Remote gateway/
    )
    expect(legacyRemoteTunnelFieldsForMode('cloud', 'https://cloud.example.com', undefined, tunnel)).toEqual({})
    expect(legacyRemoteTunnelFieldsForMode('local', '', tunnel)).toEqual({})
    expect(legacyRemoteTunnelFieldsForMode('remote', 'http://127.0.0.1:9119', undefined, tunnel)).toEqual({
      sshTunnel: tunnel
    })
  })

  it('keys an unsaved tunnelled draft by its own id and leaves a direct one URL-only', () => {
    const registry = normalizeRegistry(null)
    const url = 'http://127.0.0.1:9119'

    expect(legacyRemoteDraftSource(url, undefined, registry)).toEqual({ url })

    const draft = legacyRemoteDraftSource(url, { host: 'alice@gw-host' }, registry)

    expect(draft).toMatchObject({ url, sshTunnel: { host: 'alice@gw-host' } })
    expect(draft.id).toBeTruthy()
  })

  it('signs a tunnelled Settings draft in on its own cookie-auth jar, through its tunnel', () => {
    const registry = normalizeRegistry(null)
    const url = 'http://127.0.0.1:9119'
    const login = pendingOauthLogin(url, { sshTunnel: { host: 'alice@gw-host' } }, registry)

    expect(login).toMatchObject({ pendingAuthMode: 'oauth', pendingKind: 'remote' })
    expect(login.loginConnectionId).toBeTruthy()
    expect(login.source).toMatchObject({ id: login.loginConnectionId, sshTunnel: { host: 'alice@gw-host' } })
  })

  it('keeps a registry draft on the id its save reuses and a direct login URL-only', () => {
    const registry = normalizeRegistry(null)
    const url = 'https://gw.example.com'

    expect(pendingOauthLogin(url, { authMode: 'oauth', connectionId: 'gw', kind: 'remote' }, registry)).toEqual({
      loginConnectionId: 'gw',
      pendingAuthMode: 'oauth',
      pendingKind: 'remote',
      source: { url }
    })
    expect(pendingOauthLogin(url, null, registry)).toMatchObject({
      pendingAuthMode: '',
      pendingKind: '',
      source: { url }
    })
  })
})
