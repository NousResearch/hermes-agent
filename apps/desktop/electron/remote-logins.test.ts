import { expect, it, vi } from 'vitest'

import { createNativeAccessTokenCoordinator } from './native-access-token'
import { RemoteLogins, windowLogins } from './remote-logins'

const url = 'https://example.test/gateway'
const tokens = {
  loginId: 'native:A',
  accessToken: 'access-test',
  refreshToken: 'refresh-test',
  expiresAt: 12,
  provider: '',
  userId: ''
}

function setup() {
  const ended = vi.fn()
  const load = vi.fn().mockReturnValue(tokens)
  const logins = new RemoteLogins(ended, { load })
  const deps = {
    cloud: () => false,
    load,
    clear: vi.fn(() => {
      load.mockReturnValue(null)
    }),
    clearCookies: vi.fn().mockResolvedValue(true),
    liveCookies: vi.fn().mockResolvedValue(false),
    post: vi.fn().mockResolvedValue({ revoked: true })
  }

  return { logins, deps, ended }
}

it('Settings drops a terminally rejected login without selecting its replacement', async () => {
  const { logins, deps } = setup()
  const status = () => logins.connected(url, false)
  const coordinator = createNativeAccessTokenCoordinator({
    loadTokens: deps.load,
    clearTokens: deps.clear,
    storeTokens: vi.fn(),
    normalizeBaseUrl: u => u,
    tokenNeedsRefresh: () => true,
    isRefreshAuthRejection: () => true,
    refreshTokens: async () => {
      throw new Error('terminal')
    }
  })
  expect(status()).toBe(true)
  expect(await coordinator.ensure(url)).toBeNull()
  expect(deps.load()).toBeNull()
  expect(status()).toBe(false)
  deps.load.mockReturnValue({ ...tokens, loginId: 'native:B' })
  expect(status()).toBe(false)
  await logins.logout(url, deps)
  expect(deps.post.mock.calls[0][1].login_id).toBe('native:A')
})

it('reopens Settings for retry after the native store throws', async () => {
  const { logins, deps } = setup()
  logins.dial(url, 'first')
  deps.clear.mockImplementationOnce(() => {
    throw new Error('gateway connections store is busy')
  })
  await expect(logins.logout(url, deps)).rejects.toThrow('store is busy')
  expect(logins.connected(url, false)).toBe(true)
  expect(() => logins.dial(url, 'late')).toThrow()
  deps.load.mockReturnValue({ ...tokens, loginId: 'native:B' })
  expect(logins.connected(url, false)).toBe(false)
  deps.load.mockReturnValue(tokens)
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ connected: false })
  expect(logins.connected(url, false)).toBe(false)
})

it('blocks reconnect while cleanup leaves the original credentials and permits retry', async () => {
  const { logins, deps } = setup()
  logins.dial(url, 'first')
  deps.clear.mockImplementationOnce(() => {})
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ connected: true, replaced: false })
  expect(deps.load()).toBe(tokens)
  expect(logins.connected(url, false)).toBe(true)
  expect(() => logins.dial(url, 'late')).toThrow()
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ connected: false })
  expect(deps.load()).toBeNull()
})

it('reopens Settings for cookie cleanup without adopting a replacement', async () => {
  const { logins, deps } = setup()
  deps.load.mockReturnValue(null)
  logins.capture(url)
  deps.clearCookies.mockResolvedValueOnce(false)
  deps.liveCookies.mockResolvedValueOnce(true)
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ connected: true })
  expect(logins.connected(url, true)).toBe(true)
  expect(() => logins.dial(url, 'late')).toThrow()
  deps.load.mockReturnValue(tokens)
  expect(logins.connected(url, true)).toBe(false)
  deps.load.mockReturnValue(null)
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ connected: false })
  expect(logins.connected(url, true)).toBe(false)
})

it('retries fallback cleanup after the cookie jar becomes readable', async () => {
  const { logins, deps } = setup()
  await logins.mint(url, async mark => {
    mark()
    return 'cookie'
  })
  await logins.mint(url, async () => 'native')
  deps.clearCookies.mockResolvedValueOnce(false)
  await logins.logout(url, deps)
  expect(logins.connected(url, false)).toBe(false)
  expect(logins.connected(url, true)).toBe(true)
  expect(() => logins.dial(url, 'late')).toThrow()
  await logins.logout(url, deps)
  expect(deps.clearCookies).toHaveBeenCalledTimes(2)
  expect(logins.connected(url, true)).toBe(false)
})

it('does not offer native cleanup for an unused cookie after the record disappears', async () => {
  const { logins, deps } = setup()
  logins.capture(url)
  deps.clear.mockImplementationOnce(() => {})
  deps.liveCookies.mockResolvedValue(true)
  await logins.logout(url, deps)
  expect(logins.connected(url, true)).toBe(true)
  deps.load.mockReturnValue(null)
  expect(logins.connected(url, true)).toBe(false)
})

it('reports a new cookie login selected while native confirmation is pending', async () => {
  const { logins, deps } = setup()
  logins.capture(url)
  deps.liveCookies.mockResolvedValue(true)
  const pending = logins.logout(url, deps)
  logins.signIn(url, null)
  await expect(pending).resolves.toMatchObject({ connected: true, replaced: true })
  expect(deps.clearCookies).not.toHaveBeenCalled()
})

it('counts a live Cloud cookie even with captured native tokens', async () => {
  const { logins, deps } = setup()
  logins.capture(url)
  deps.cloud = () => true
  deps.liveCookies.mockResolvedValue(true)
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ connected: true, replaced: false })
  expect(deps.clearCookies).toHaveBeenCalledOnce()
  expect(deps.post).not.toHaveBeenCalled()
})

it('ignores an unused cookie after confirmed native sign-out', async () => {
  const { logins, deps } = setup()
  logins.dial(url, 'native')
  deps.liveCookies.mockResolvedValue(true)
  const result = await logins.logout(url, deps)
  const retry = await logins.logout(url, deps)
  expect(deps.load()).toBeNull()
  expect(deps.clearCookies).not.toHaveBeenCalled()
  expect(result.remoteConfirmed).toBe(true)
  expect([result.connected, retry.connected, logins.connected(url, true)]).toEqual([false, false, false])
})

it('stops only the selected login before waiting for a gateway reply', async () => {
  const { logins, deps, ended } = setup()
  const id = (base: string) => new URL(logins.dial(base, 'test')).searchParams.get('desktop_login')
  const first = id(url)
  const other = id(url + '/other')
  const pending = logins.mint(url, async () => 'late')
  const logout = logins.logout(url, deps)

  expect(ended).toHaveBeenCalledWith(first)
  expect(deps.clear).toHaveBeenCalledWith(url, 'login:native:A')
  expect(deps.clearCookies).not.toHaveBeenCalled()
  expect(deps.post).toHaveBeenCalledWith(
    url + '/auth/native/logout',
    { token: tokens.refreshToken, access_token: tokens.accessToken, login_id: tokens.loginId },
    { timeoutMs: 5000 }
  )
  expect(() => id(url)).toThrow()
  await expect(logins.mint(url, async () => 'again')).rejects.toMatchObject({ needsOauthLogin: true })
  deps.load.mockImplementation((key: string) => (key === url ? null : tokens))
  expect(id(url + '/other')).toBe(other)
  await expect(logout).resolves.toMatchObject({ remoteConfirmed: true, connected: false })
  deps.load.mockReturnValue(tokens)
  logins.signIn(url)
  expect(ended).toHaveBeenCalledOnce()
  expect(id(url)).not.toBe(first)
  await expect(pending).rejects.toMatchObject({ needsOauthLogin: true })
})

it.each(['offline', 'older', 'legacy', 'cloud'])('finishes local cleanup: %s', async mode => {
  const { logins, deps } = setup()
  deps.cloud = () => mode === 'cloud'
  if (mode === 'legacy') {
    deps.load.mockReturnValue({ ...tokens, loginId: undefined })
  }
  logins.capture(url)
  if (mode === 'offline') {
    deps.post.mockRejectedValue(new Error('offline'))
  } else {
    deps.post.mockResolvedValue({ ok: true })
  }
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ remoteConfirmed: false })
  expect(deps.clear).toHaveBeenCalledOnce()
  expect(deps.post).toHaveBeenCalledTimes(['cloud', 'legacy'].includes(mode) ? 0 : 1)
})

it('targets only the requesting sender, even for the same login and URL', async () => {
  const { deps } = setup()
  const forWindow = windowLogins(deps)
  const first = { send: vi.fn() }
  const other = { send: vi.fn() }
  const a = forWindow(first).capture(url)
  const b = forWindow(other).capture(url)
  await forWindow(first).logout(url, deps)
  expect(first.send).toHaveBeenCalledWith('hermes:remote-logout', a.id)
  expect(other.send).not.toHaveBeenCalled()
  expect(b.ended).toBe(false)
  expect(a.ended).toBe(true)
  expect(() => forWindow(first).dial(url, 'late')).toThrow()
})

it('signs out with the latest tokens for the selected login', async () => {
  const { logins, deps } = setup()
  logins.capture(url)
  const renewed = { ...tokens, accessToken: 'renewed-access', refreshToken: 'renewed-refresh' }
  deps.load.mockReturnValue(renewed)
  await logins.logout(url, deps)
  expect(deps.post.mock.calls[0][1]).toEqual({
    login_id: tokens.loginId,
    token: renewed.refreshToken,
    access_token: renewed.accessToken
  })
})

it('never selects a replacement from the shared cache on logout or redial', async () => {
  const { logins, deps, ended } = setup()
  const first = logins.capture(url)
  deps.load.mockReturnValue({ ...tokens, loginId: 'native:B' })
  const issue = vi.fn(async () => 'ticket')
  await expect(logins.mint(url, issue)).rejects.toMatchObject({ needsOauthLogin: true })
  expect(issue).not.toHaveBeenCalled()
  await logins.logout(url, deps)
  expect(ended).toHaveBeenCalledWith(first.id)
  expect(deps.post.mock.calls[0][1].login_id).toBe('native:A')
})

it.each(['failed', 'replaced'])('does not clear a cookie after a %s fallback mint', async mode => {
  const { logins, deps } = setup()
  const ticket = logins.mint(url, async onCookie => {
    onCookie()
    if (mode === 'failed') {
      throw new Error('mint failed')
    }
    return 'ticket'
  })
  if (mode === 'failed') {
    await expect(ticket).rejects.toThrow('mint failed')
  } else {
    await ticket
    deps.load.mockReturnValue({ ...tokens, loginId: 'native:B' })
  }
  await logins.logout(url, deps)
  expect(deps.clearCookies).not.toHaveBeenCalled()
})

it('does not revoke a login this window never selected', async () => {
  const { logins, deps } = setup()
  await logins.logout(url, deps)
  expect(deps.post).not.toHaveBeenCalled()
  expect(deps.clear).not.toHaveBeenCalled()
  expect(deps.clearCookies).not.toHaveBeenCalled()
})

it('allows a deliberate sign-out of an observed replacement before the first reply', async () => {
  const { logins, deps } = setup()
  const reply = Promise.withResolvers<{ revoked: boolean }>()
  deps.post.mockReturnValueOnce(reply.promise)
  logins.capture(url)
  const first = logins.logout(url, deps)
  deps.load.mockReturnValue({ ...tokens, loginId: 'native:B' })
  logins.signIn(url)
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ remoteConfirmed: true })
  expect(deps.post).toHaveBeenLastCalledWith(
    expect.any(String),
    expect.objectContaining({ login_id: 'native:B' }),
    expect.anything()
  )
  reply.resolve({ revoked: true })
  await first
  expect(() => logins.dial(url, 'again')).toThrow()
})

it('discards a mint that crossed a replacement login', async () => {
  const { logins } = setup()
  const pending = logins.mint(url, async () => 'late')
  logins.signIn(url)
  await expect(pending).rejects.toMatchObject({ needsOauthLogin: true })
})
it.each(['cookies', 'confirmation'])(
  'keeps Sign in available when another window replaces the login during %s',
  async phase => {
    const { logins, deps } = setup()
    const wait = Promise.withResolvers<boolean>()
    if (phase === 'cookies') {
      deps.clearCookies.mockReturnValue(wait.promise)
    } else {
      deps.post.mockReturnValue(wait.promise.then(revoked => ({ revoked })))
    }
    logins.signIn(url, phase === 'cookies' ? null : tokens)
    const result = logins.logout(url, deps)
    deps.load.mockReturnValue({ ...tokens, loginId: 'native:B' })
    wait.resolve(true)
    await expect(result).resolves.toMatchObject({ connected: false, replaced: true })
    expect(logins.connected(url, false)).toBe(false)
  }
)

it.each(['cookies', 'confirmation'])('reports the replacement login during %s', async phase => {
  const { logins, deps } = setup()
  const reply = Promise.withResolvers<{ revoked: boolean }>()
  const cookies = Promise.withResolvers<boolean>()
  deps.post.mockReturnValue(reply.promise)
  deps.clearCookies.mockReturnValue(cookies.promise)
  logins.signIn(url, phase === 'cookies' ? null : tokens)
  const result = logins.logout(url, deps)
  if (phase === 'confirmation') {
    cookies.resolve(true)
    await new Promise(resolve => setImmediate(resolve))
  }
  deps.load.mockReturnValue(tokens)
  logins.signIn(url)
  cookies.resolve(true)
  reply.resolve({ revoked: true })
  await expect(result).resolves.toMatchObject({
    connected: true,
    replaced: true,
    remoteConfirmed: phase === 'confirmation'
  })
})

it.each(['native', 'cookie'])(
  'a window whose login ended dials again on a %s sign-in it is told of, and one that has it keeps its ticket',
  async kind => {
    const { deps } = setup()
    const forWindow = windowLogins(deps)
    const refused = forWindow({ send: vi.fn() })
    const signedIn = forWindow({ send: vi.fn() })
    refused.capture(url)

    if (kind === 'cookie') {
      await refused.logout(url, deps)
    }

    const next = kind === 'native' ? { ...tokens, loginId: 'native:B' } : null
    deps.load.mockReturnValue(next)
    signedIn.signIn(url, next)
    expect(() => refused.dial(url, 'before')).toThrow()

    const pending = signedIn.mint(url, async () => 'ticket')
    refused.adopt(url)
    signedIn.adopt(url)
    expect(refused.dial(url, 'after')).toContain('ticket=after')
    await expect(pending).resolves.toBe('ticket')
  }
)
