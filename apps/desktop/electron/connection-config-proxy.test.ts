import assert from 'node:assert/strict'

import { describe, test } from 'vitest'

import {
  buildGatewayWsUrl,
  inheritedProxyTokenForMerge,
  isCookieAuthMode,
  normAuthMode,
  profileRemoteOverride,
  proxyTokenInheritanceAllowed,
  resolveAuthMode,
  resolveConnectionInputToken,
  resolveInheritedRemoteToken,
  resolveTestWsUrl,
  sameRemoteBaseUrl
} from './connection-config'

describe('auth-proxy connection config helpers', () => {
  test('normAuthMode and isCookieAuthMode recognize proxy', () => {
    assert.equal(normAuthMode('proxy'), 'proxy')
    assert.equal(normAuthMode('oauth'), 'oauth')
    assert.equal(normAuthMode('token'), 'token')
    assert.equal(normAuthMode('weird'), 'token')
    assert.equal(isCookieAuthMode('oauth'), true)
    assert.equal(isCookieAuthMode('proxy'), true)
    assert.equal(isCookieAuthMode('token'), false)
  })

  test('profileRemoteOverride preserves proxy authMode and captured token', () => {
    const config = {
      profiles: {
        gateway: { mode: 'remote', url: 'https://y', authMode: 'proxy', token: { value: 'webapp' } }
      }
    }

    assert.equal(profileRemoteOverride(config, 'gateway')?.authMode, 'proxy')
    assert.deepEqual(profileRemoteOverride(config, 'gateway')?.token, { value: 'webapp' })
  })

  test('buildGatewayWsUrl omits ?token when empty and resolveTestWsUrl supports proxy', async () => {
    assert.equal(buildGatewayWsUrl('https://host', null), 'wss://host/api/ws')
    assert.equal(buildGatewayWsUrl('https://host', ''), 'wss://host/api/ws')
    assert.equal(buildGatewayWsUrl('https://host/hermes', undefined), 'wss://host/hermes/api/ws')
    assert.equal(
      await resolveTestWsUrl('https://gw.example.com', 'proxy', 'webapp-token'),
      'wss://gw.example.com/api/ws?token=webapp-token'
    )
    assert.equal(await resolveTestWsUrl('https://gw.example.com', 'proxy', null), 'wss://gw.example.com/api/ws')
    assert.equal(
      await resolveTestWsUrl('https://gw.example.com/hermes', 'proxy', ''),
      'wss://gw.example.com/hermes/api/ws'
    )
  })

  test('resolveAuthMode accepts proxy explicitly and inherits saved proxy', () => {
    assert.equal(resolveAuthMode('proxy', 'token'), 'proxy')
    assert.equal(resolveAuthMode('token', 'proxy'), 'token')
    assert.equal(resolveAuthMode(undefined, 'proxy'), 'proxy')
    assert.equal(resolveAuthMode('', 'proxy'), 'proxy')
  })

  test('sameRemoteBaseUrl normalizes URLs and rejects malformed values', () => {
    assert.equal(sameRemoteBaseUrl('https://gw.example/hermes/', 'https://gw.example/hermes'), true)
    assert.equal(sameRemoteBaseUrl('https://gw.example/a', 'https://gw.example/b'), false)
    assert.equal(sameRemoteBaseUrl(undefined, 'https://gw.example'), false)
    assert.equal(sameRemoteBaseUrl('not a url', 'https://gw.example'), false)
  })

  test('proxy token inheritance requires existing proxy at the same normalized URL', () => {
    assert.equal(
      proxyTokenInheritanceAllowed({
        existingAuthMode: 'proxy',
        existingUrl: 'https://gw.example/hermes/',
        nextAuthMode: 'proxy',
        nextUrl: 'https://gw.example/hermes'
      }),
      true
    )
    assert.equal(
      proxyTokenInheritanceAllowed({
        existingAuthMode: 'token',
        existingUrl: 'https://gw.example/hermes',
        nextAuthMode: 'proxy',
        nextUrl: 'https://gw.example/hermes'
      }),
      false
    )
    assert.equal(
      proxyTokenInheritanceAllowed({
        existingAuthMode: 'proxy',
        existingUrl: 'https://gw.example/hermes',
        nextAuthMode: 'proxy',
        nextUrl: 'https://other.example/hermes'
      }),
      false
    )
  })

  test('inherited token helpers preserve explicit tokens and clear stale proxy tokens', () => {
    const existing = {
      id: 'gw',
      kind: 'remote',
      authMode: 'proxy',
      url: 'https://gw.example',
      token: { value: 'captured' }
    }

    assert.deepEqual(
      resolveInheritedRemoteToken(undefined, existing, 'proxy', 'https://gw.example'),
      existing.token
    )
    assert.equal(resolveInheritedRemoteToken(undefined, existing, 'proxy', 'https://other.example'), undefined)
    assert.equal(resolveInheritedRemoteToken(undefined, existing, 'token', 'https://gw.example'), undefined)
    assert.deepEqual(
      resolveInheritedRemoteToken({ value: 'fresh' }, existing, 'proxy', 'https://other.example'),
      { value: 'fresh' }
    )
    assert.deepEqual(
      resolveConnectionInputToken(undefined, 'gw', [existing], 'proxy', 'https://gw.example'),
      existing.token
    )
    assert.deepEqual(inheritedProxyTokenForMerge(existing, { authMode: 'proxy', url: 'https://gw.example' }), existing.token)
    assert.equal(
      inheritedProxyTokenForMerge(existing, {
        authMode: 'proxy',
        token: { value: 'explicit' },
        url: 'https://gw.example'
      }),
      undefined
    )
  })
})
