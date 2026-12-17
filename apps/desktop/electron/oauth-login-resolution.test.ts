import { describe, expect, it } from 'vitest'

import {
  oauthTargetIdentity,
  proxyLoginCancelledResult,
  resolveOauthLoginTarget
} from './oauth-login-resolution'
import { connectionOauthPartition, LEGACY_OAUTH_PARTITION, resolveOauthPartition } from './oauth-partition'

const BASE = 'https://gw.example/hermes'

function registry(primary: string, connections: any[]) {
  return { connections: [{ id: 'local', kind: 'local', label: 'This device' }, ...connections], primary }
}

function partitionFor(target: ReturnType<typeof resolveOauthLoginTarget>, reg: { connections: any[]; primary: string }) {
  return resolveOauthPartition(BASE, {
    registry: reg,
    v1RemoteUrl: '',
    ...oauthTargetIdentity(target)
  })
}

describe('resolveOauthLoginTarget', () => {
  it('gives a new registry draft its own id even when a saved connection matches URL and authMode', () => {
    const reg = registry('local', [
      {
        id: 'saved-proxy',
        kind: 'remote',
        label: 'Saved',
        url: BASE,
        authMode: 'proxy',
        token: { value: 'saved' }
      }
    ])
    const target = resolveOauthLoginTarget({
      baseUrl: BASE,
      config: { mode: 'local', profiles: {}, remote: {} },
      opts: { authMode: 'proxy', connectionId: null, kind: 'remote', label: '' },
      registry: reg
    })

    expect(target.loginConnectionId).toBe('connection')
    expect(target.loginConnectionId).not.toBe('saved-proxy')
    expect(target.savedConnectionId).toBe('saved-proxy')
    expect(target.loginAuthMode).toBe('proxy')
    expect(target.pendingKind).toBe('remote')
    expect(target.pendingAuthMode).toBe('proxy')
    expect(partitionFor(target, reg)).toBe(connectionOauthPartition('connection'))

    const savedTarget = resolveOauthLoginTarget({
      baseUrl: BASE,
      config: { mode: 'local', profiles: {}, remote: {} },
      opts: undefined,
      registry: reg
    })

    expect(savedTarget.loginConnectionId).toBe('saved-proxy')
    expect(partitionFor(savedTarget, reg)).toBe(connectionOauthPartition('saved-proxy'))
  })

  it('uses an explicit connectionId over draft label/kind and preserves it on cancellation', () => {
    const reg = registry('local', [
      { id: 'saved-proxy', kind: 'remote', label: 'Saved', url: BASE, authMode: 'proxy' }
    ])
    const target = resolveOauthLoginTarget({
      baseUrl: BASE,
      config: { mode: 'local', profiles: {}, remote: {} },
      opts: { authMode: 'proxy', connectionId: 'draft-id', kind: 'remote', label: 'Draft' },
      registry: reg
    })

    expect(target.loginConnectionId).toBe('draft-id')
    expect(partitionFor(target, reg)).toBe(connectionOauthPartition('draft-id'))

    const cancelled = proxyLoginCancelledResult(BASE, target)

    expect(cancelled).toEqual({
      baseUrl: BASE,
      cancelled: true,
      connected: false,
      connectionId: 'draft-id',
      ok: false
    })
  })

  it('does not inherit a saved entry shape for a draft switching auth mode', () => {
    const reg = registry('local', [
      { id: 'saved-proxy', kind: 'remote', label: 'Saved', url: BASE, authMode: 'proxy' }
    ])
    const target = resolveOauthLoginTarget({
      baseUrl: BASE,
      config: { mode: 'local', profiles: {}, remote: {} },
      opts: { authMode: 'oauth', connectionId: null, kind: 'remote', label: 'New OAuth' },
      registry: reg
    })

    expect(target.loginConnectionId).toBe('new-oauth')
    expect(target.loginAuthMode).toBe('oauth')
    expect(target.pendingKind).toBe('remote')
    expect(target.pendingAuthMode).toBe('oauth')
    expect(partitionFor(target, reg)).toBe(connectionOauthPartition('new-oauth'))
  })

  it('resolves a saved non-primary OAuth remote from a single-arg call to its saved id and private jar', () => {
    const reg = registry('local', [
      { id: 'saved-oauth', kind: 'remote', label: 'OAuth', url: BASE, authMode: 'oauth' }
    ])
    const target = resolveOauthLoginTarget({
      baseUrl: BASE,
      config: { mode: 'local', profiles: {}, remote: {} },
      opts: undefined,
      registry: reg
    })

    expect(target.loginConnectionId).toBe('saved-oauth')
    expect(target.loginAuthMode).toBe('oauth')
    expect(target.pendingKind).toBe('remote')
    expect(target.pendingAuthMode).toBe('oauth')
    expect(partitionFor(target, reg)).toBe(connectionOauthPartition('saved-oauth'))
  })

  it('resolves saved proxy identity for the minimal boot/settings authMode-only call', () => {
    const reg = registry('local', [
      { id: 'saved-proxy', kind: 'remote', label: 'Proxy', url: BASE, authMode: 'proxy' }
    ])
    const target = resolveOauthLoginTarget({
      baseUrl: BASE,
      config: { mode: 'local', profiles: {}, remote: {} },
      opts: { authMode: 'proxy' },
      registry: reg
    })

    expect(target.loginConnectionId).toBe('saved-proxy')
    expect(target.loginAuthMode).toBe('proxy')
    expect(target.pendingKind).toBe('remote')
    expect(target.pendingAuthMode).toBe('proxy')
    expect(partitionFor(target, reg)).toBe(connectionOauthPartition('saved-proxy'))
  })

  it('resolves a legacy v1 proxy remote without a registry entry to the legacy jar with its documented shape', () => {
    const reg = registry('local', [])
    const config = {
      mode: 'remote',
      profiles: {},
      remote: { url: BASE, authMode: 'proxy' }
    }
    const target = resolveOauthLoginTarget({
      baseUrl: BASE,
      config,
      opts: { authMode: 'proxy' },
      registry: reg
    })

    expect(target.loginConnectionId).toBe('')
    expect(target.loginAuthMode).toBe('proxy')
    expect(target.pendingKind).toBe('remote')
    expect(target.pendingAuthMode).toBe('proxy')
    expect(partitionFor(target, reg)).toBe(LEGACY_OAUTH_PARTITION)
  })
})
