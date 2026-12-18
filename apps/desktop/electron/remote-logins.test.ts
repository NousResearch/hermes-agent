import { expect, it, vi } from 'vitest'

import { RemoteLogins } from './remote-logins'

const url = 'https://example.test/gateway'
const tokens = { accessToken: 'access-test', refreshToken: 'refresh-test', expiresAt: 12, provider: '', userId: '' }

function setup() {
  const ended = vi.fn()
  const logins = new RemoteLogins(ended)
  const deps = {
    cloud: () => false,
    load: vi.fn().mockReturnValueOnce(tokens).mockReturnValue(null),
    clear: vi.fn(),
    clearCookies: vi.fn().mockResolvedValue(true),
    liveCookies: vi.fn().mockResolvedValue(false),
    post: vi.fn().mockResolvedValue({ revoked: true })
  }

  return { logins, deps, ended }
}

it('stops only the selected login before waiting for a gateway reply', async () => {
  const { logins, deps, ended } = setup()
  const id = (base: string) => new URL(logins.dial(base, 'test')).searchParams.get('desktop_login')
  const first = id(url)
  const other = id(url + '/other')
  const pending = logins.mint(url, async () => 'late')
  const logout = logins.logout(url, deps)

  expect(ended).toHaveBeenCalledWith({ id: first, paused: true })
  expect(deps.clear).toHaveBeenCalledWith(url)
  expect(deps.clearCookies).toHaveBeenCalledWith(url)
  expect(deps.post).toHaveBeenCalledWith(url + '/auth/native/logout', { token: tokens.refreshToken, access_token: tokens.accessToken }, { timeoutMs: 5000 })
  expect(() => id(url)).toThrow()
  await expect(logins.mint(url, async () => 'again')).rejects.toMatchObject({ needsOauthLogin: true })
  expect(id(url + '/other')).toBe(other)
  await expect(logout).resolves.toMatchObject({ remoteConfirmed: true, connected: false })
  logins.change(url, true)
  expect(ended).toHaveBeenLastCalledWith({ id: first, paused: false })
  expect(id(url)).not.toBe(first)
  await expect(pending).rejects.toMatchObject({ needsOauthLogin: true })
})

it.each(['offline', 'older', 'legacy', 'cloud'])('finishes local cleanup: %s', async mode => {
  const { logins, deps } = setup()
  deps.cloud = () => mode === 'cloud'
  if (mode === 'offline') {
    deps.post.mockRejectedValue(new Error('offline'))
  } else {
    deps.post.mockResolvedValue(mode === 'legacy' ? { revoked: false } : { ok: true })
  }
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ remoteConfirmed: false })
  expect(deps.clear).toHaveBeenCalledWith(url)
  expect(deps.clearCookies).toHaveBeenCalledWith(url)
  expect(deps.post).toHaveBeenCalledTimes(mode === 'cloud' ? 0 : 1)
})

it('still clears local state when the native store cannot be read', async () => {
  const { logins, deps, ended } = setup()
  logins.dial(url, 'test')
  deps.load.mockReset().mockImplementationOnce(() => { throw new Error('unavailable') })
  await expect(logins.logout(url, deps)).resolves.toMatchObject({ remoteConfirmed: false })
  expect(ended).toHaveBeenCalledOnce()
  expect(deps.clear).toHaveBeenCalledWith(url)
  expect(deps.clearCookies).toHaveBeenCalledWith(url)
})

it('discards a mint that crossed a replacement login', async () => {
  const { logins } = setup()
  const pending = logins.mint(url, async () => 'late')
  logins.change(url, true)
  await expect(pending).rejects.toMatchObject({ needsOauthLogin: true })
})
