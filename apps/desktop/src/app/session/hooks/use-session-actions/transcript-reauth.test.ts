// @vitest-environment jsdom

import { GatewayReauthRequiredError } from '@hermes/shared'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopOauthLoginResult } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $sessionResumeRequest, setConnection } from '@/store/session'

import { deferred } from '../../../../test/deferred'

import { $historySignIn, offerHistorySignIn } from './transcript-reauth'

const origin = 'https://owner.example'
const connectionId = 'owner'
const owner = { connectionId, profile: 'default' }
const refusal = new Error(
  '401: {"error":"session_expired","reason":"invalid_or_expired_session","login_url":"https://untrusted.example/login"}'
)
const login = vi.fn()
const logout = vi.fn()

function registry(url = origin, authMode: 'oauth' | 'token' = 'oauth') {
  $connectionsRegistry.set({
    primary: 'other',
    version: 2,
    secureTokenStorage: true,
    connections: [
      { id: connectionId, kind: 'remote', label: 'Owner', url, authMode, tokenPreview: null, tokenSet: false },
      {
        id: 'other',
        kind: 'remote',
        label: 'Other',
        url: 'https://other.example',
        authMode: 'oauth',
        tokenPreview: null,
        tokenSet: false
      }
    ]
  })
}

function offer(error = refusal, isCurrent = () => true) {
  return offerHistorySignIn({ error, owner, scope: owner, storedSessionId: 'stored-id', isCurrent })
}

beforeEach(() => {
  login.mockReset().mockResolvedValue({ ok: true, connected: true })
  logout.mockReset().mockResolvedValue({ ok: true, connected: false })
  vi.stubGlobal('hermesDesktop', { oauthLoginConnectionConfig: login, oauthLogoutConnectionConfig: logout })
  registry()
  setConnection({ mode: 'remote', connectionId: 'other', authMode: 'oauth', baseUrl: 'https://other.example' } as never)
  $sessionResumeRequest.set(null)
})

afterEach(() => {
  vi.unstubAllGlobals()
  $historySignIn.set(null)
  $connectionsRegistry.set(null)
  $sessionResumeRequest.set(null)
  setConnection(null)
})

it.each([
  '401: {"detail":"Unauthorized"}',
  '403: {"error":"unauthenticated","reason":"no_cookie"}',
  '502: <html>Gateway unavailable</html>',
  'request timed out'
])('does not request reauthentication for %s', message => {
  expect(offer(new Error(message))).toBe(false)
  expect($historySignIn.get()).toBeNull()
})

it('offers sign-in when the dial itself was refused, before any history read', () => {
  expect(offer(new GatewayReauthRequiredError('The remote Hermes machine uses OAuth, but you are not signed in.'))).toBe(true)
  expect($historySignIn.get()?.connectionId).toBe(connectionId)
})

it('does not turn a token-mode gateway refusal into an OAuth login', () => {
  registry(origin, 'token')
  expect(offer()).toBe(false)
  expect($historySignIn.get()).toBeNull()
})

it('uses the pinned saved gateway, ignores the supplied login URL, and never resumes a chat the user has left', async () => {
  const pending = deferred<DesktopOauthLoginResult>()
  login.mockReturnValue(pending.promise)
  let current = true
  expect(offer(refusal, () => current)).toBe(true)
  const action = $historySignIn.get()!.signIn

  const done = action()
  await Promise.resolve()
  expect(login).toHaveBeenCalledExactlyOnceWith(origin, { connectionId, kind: 'remote', authMode: 'oauth' })
  expect(logout).toHaveBeenCalledExactlyOnceWith(origin)
  expect($historySignIn.get()?.pending).toBe(true)
  action()
  expect(login).toHaveBeenCalledTimes(1)

  current = false
  pending.resolve({ ok: true, connected: true })
  await done
  expect($sessionResumeRequest.get()).toBeNull()
})

it('does not use a connection that was edited after the history refusal', () => {
  expect(offer()).toBe(true)
  registry('https://replacement.example')
  $historySignIn.get()?.signIn()
  expect(logout).not.toHaveBeenCalled()
  expect(login).not.toHaveBeenCalled()
})
