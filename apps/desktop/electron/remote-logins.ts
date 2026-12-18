import { randomUUID } from 'node:crypto'

import { makeReauthRequiredError } from './backend-health'
import { buildGatewayWsUrlWithTicket, normalizeRemoteBaseUrl } from './connection-config'
import { nativeLoginKey, nativeRefreshUrl, type NativeTokenSet } from './native-oauth'

// One instance per WebContents. A cache reload is not a sign-in in this window.
export class RemoteLogins {
  private readonly slots = new Map<string, { id: string; tokens: NativeTokenSet | null; ended: boolean }>()

  constructor(
    private readonly closeChats: (id: string) => void,
    private readonly cache: { load(url: string): NativeTokenSet | null }
  ) {}

  signIn(url: string, tokens = this.cache.load(url)) {
    const slot = { id: randomUUID(), tokens, ended: false }
    this.slots.set(normalizeRemoteBaseUrl(url), slot)
    return slot
  }

  capture(url: string) {
    return this.slots.get(normalizeRemoteBaseUrl(url)) ?? this.signIn(url)
  }

  private current(url: string) {
    const slot = this.capture(url)
    const tokens = this.cache.load(normalizeRemoteBaseUrl(url))
    if (slot.ended || nativeLoginKey(tokens) !== nativeLoginKey(slot.tokens)) {
      throw makeReauthRequiredError()
    }
    slot.tokens = tokens
    return slot.id
  }

  async mint(url: string, issue: () => Promise<string>) {
    const id = this.current(url)
    const ticket = await issue()
    if (id !== this.current(url)) {
      throw makeReauthRequiredError()
    }
    return ticket
  }

  dial = (url: string, ticket: string) =>
    `${buildGatewayWsUrlWithTicket(url, ticket)}&desktop_login=${this.current(url)}`

  async logout(baseUrl: string, deps: {
    cloud: (url: string) => boolean
    clear: (url: string, login?: string) => void
    clearCookies: (url: string) => Promise<boolean>
    liveCookies: (url: string) => Promise<boolean>
    post: (url: string, body: unknown, options: { timeoutMs: number }) => Promise<unknown>
  }) {
    const key = normalizeRemoteBaseUrl(baseUrl)
    const cloud = deps.cloud(key)
    const slot = this.slots.get(key)
    const tokens = slot?.tokens
    let confirmed: Promise<boolean> | false = false
    if (!cloud && slot) {
      slot.ended = true
      this.closeChats(slot.id)
    }
    try {
      if (!cloud && tokens?.loginId) {
        const endpoint = new URL('logout', nativeRefreshUrl(key)).href
        const body = { token: tokens.refreshToken || tokens.accessToken, access_token: tokens.accessToken, login_id: tokens.loginId }
        confirmed = deps.post(endpoint, body, { timeoutMs: 5000 })
          .then(result => (result as { revoked?: boolean })?.revoked === true, () => false)
      }
    } finally {
      if (cloud || tokens) {
        deps.clear(key, cloud ? undefined : nativeLoginKey(tokens))
      }
      if (cloud || (slot && !tokens)) {
        await deps.clearCookies(key)
      }
    }
    const remoteConfirmed = await confirmed
    const cookies = await deps.liveCookies(key)
    const saved = this.cache.load(key)
    const connected = cookies || !!saved
    const replaced = connected && !cloud && (this.slots.get(key) !== slot || Boolean(saved && nativeLoginKey(saved) !== nativeLoginKey(tokens)))
    return { ok: true, connected, remoteConfirmed, replaced }
  }
}

interface Sender { send(channel: string, id: string): void }

export function windowLogins(cache: { load(url: string): NativeTokenSet | null }) {
  const windows = new WeakMap<Sender, RemoteLogins>()
  return (sender: Sender) => {
    let logins = windows.get(sender)
    if (!logins) {
      logins = new RemoteLogins(id => sender.send('hermes:remote-logout', id), cache)
      windows.set(sender, logins)
    }
    return logins
  }
}
