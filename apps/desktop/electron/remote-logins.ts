import { randomUUID } from 'node:crypto'

import { makeReauthRequiredError } from './backend-health'
import { buildGatewayWsUrlWithTicket, normalizeRemoteBaseUrl } from './connection-config'
import { nativeLoginKey, nativeRefreshUrl, type NativeTokenSet } from './native-oauth'

// One instance per WebContents. A cache reload is not a sign-in in this window.
export class RemoteLogins {
  private readonly slots = new Map<
    string,
    { id: string; tokens: NativeTokenSet | null; ended: boolean; usedCookie: boolean; retryCleanup: boolean }
  >()

  constructor(
    private readonly closeChats: (id: string) => void,
    private readonly cache: LoginCache
  ) {}

  signIn(url: string, tokens = this.cache.load(url)) {
    const slot = { id: randomUUID(), tokens, ended: false, usedCookie: false, retryCleanup: false }
    this.slots.set(normalizeRemoteBaseUrl(url), slot)
    return slot
  }

  /** Take up a sign-in confirmed in another window, for a window whose own login stopped working. */
  adopt(url: string) {
    const slot = this.slots.get(normalizeRemoteBaseUrl(url))
    // The window that signed in already holds it; a new slot would drop the ticket it is minting.
    if (!slot || slot.ended || nativeLoginKey(slot.tokens) !== nativeLoginKey(this.cache.load(url))) {
      this.signIn(url)
    }
  }

  capture(url: string) {
    return this.slots.get(normalizeRemoteBaseUrl(url)) ?? this.signIn(url)
  }

  connected(url: string, cookies: boolean) {
    const slot = this.capture(url)
    const saved = this.cache.load(url)
    // Pending cleanup keeps Sign out available without allowing another dial.
    if (slot.ended && !slot.retryCleanup) {
      return false
    }
    return saved
      ? nativeLoginKey(slot.tokens) === nativeLoginKey(saved)
      : cookies && (!slot.ended || !slot.tokens || slot.usedCookie)
  }

  private current(url: string, mintedFor?: string) {
    const slot = this.capture(url)
    const tokens = this.cache.load(url)
    if (
      slot.ended ||
      (mintedFor && mintedFor !== slot.id) ||
      (tokens && nativeLoginKey(tokens) !== nativeLoginKey(slot.tokens))
    ) {
      throw makeReauthRequiredError()
    }
    // A successful cookie fallback can outlive terminal native cleanup.
    slot.tokens = mintedFor ? tokens : (tokens ?? slot.tokens)
    return slot.id
  }

  async mint(url: string, issue: (onCookie: () => void) => Promise<string>) {
    const id = this.current(url)
    let usedCookie = false
    const ticket = await issue(() => {
      usedCookie = true
    })
    this.current(url, id)
    this.capture(url).usedCookie ||= usedCookie
    return ticket
  }

  dial = (url: string, ticket: string) =>
    `${buildGatewayWsUrlWithTicket(url, ticket)}&desktop_login=${this.current(url)}`

  async logout(
    baseUrl: string,
    deps: {
      cloud: (url: string) => boolean
      clear: (url: string, login?: string) => void
      clearCookies: (url: string) => Promise<boolean>
      liveCookies: (url: string) => Promise<boolean>
      post: (url: string, body: unknown, options: { timeoutMs: number }) => Promise<unknown>
    }
  ) {
    const key = normalizeRemoteBaseUrl(baseUrl)
    const cloud = deps.cloud(key)
    const slot = this.slots.get(key)
    const tokens = slot?.tokens
    const fallback = slot?.usedCookie && nativeLoginKey(this.cache.load(key) ?? tokens) === nativeLoginKey(tokens)
    if (!cloud && slot) {
      Object.assign(slot, { ended: true, retryCleanup: true })
      this.closeChats(slot.id)
    }
    const revoke = async () => {
      if (cloud || !tokens?.loginId) {
        return false
      }
      const cached = this.cache.load(key)
      const active = cached?.loginId === tokens.loginId ? cached : tokens
      const body = {
        token: active.refreshToken || active.accessToken,
        access_token: active.accessToken,
        login_id: tokens.loginId
      }
      const result = await deps.post(new URL('logout', nativeRefreshUrl(key)).href, body, { timeoutMs: 5000 })
      return (result as { revoked?: boolean })?.revoked === true
    }
    const confirmed = revoke().catch(() => false)
    if (cloud || tokens) {
      deps.clear(key, cloud ? undefined : nativeLoginKey(tokens))
    }
    const clearCookie = cloud || (slot && !tokens) || fallback
    const cookiePending = clearCookie && !(await deps.clearCookies(key))
    if (fallback && !cookiePending) {
      slot.usedCookie = false
    }
    const status = (cookies: boolean) => {
      const saved = this.cache.load(key)
      const switched = this.slots.get(key) !== slot
      const remaining = !!saved || (cookies && (cloud || !tokens || slot?.usedCookie || switched))
      const replaced =
        remaining && !cloud && (switched || Boolean(saved && nativeLoginKey(saved) !== nativeLoginKey(tokens)))
      const connected = replaced ? this.slots.has(key) && this.connected(key, cookies) : remaining
      if (slot && !cloud) {
        slot.retryCleanup = !replaced && (connected || !!cookiePending)
      }
      return { connected, replaced }
    }
    const remoteConfirmed = await confirmed
    return { ok: true, remoteConfirmed, ...status(await deps.liveCookies(key)) }
  }
}

interface Sender {
  send(channel: string, id: string): void
}
interface LoginCache {
  load(url: string): NativeTokenSet | null
}

export function windowLogins(cache: LoginCache) {
  const windows = new WeakMap<Sender, RemoteLogins>()
  return (sender: Sender) => {
    const logins = windows.get(sender) ?? new RemoteLogins(id => sender.send('hermes:remote-logout', id), cache)
    windows.set(sender, logins)
    return logins
  }
}
