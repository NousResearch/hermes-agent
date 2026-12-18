import { randomUUID } from 'node:crypto'

import { makeReauthRequiredError } from './backend-health'
import { buildGatewayWsUrlWithTicket, normalizeRemoteBaseUrl } from './connection-config'
import { nativeRefreshUrl, type NativeTokenSet } from './native-oauth'

// One opaque generation per native store slot, independent of token rotation. Windows
// remember the generation they dialed, not the current registry or Settings draft.
export class RemoteLogins {
  private readonly slots = new Map<string, string>()
  private readonly paused = new Set<string>()

  constructor(private readonly ended: (event: { id: string; paused: boolean }) => void) {}

  private current(url: string) {
    const key = normalizeRemoteBaseUrl(url)
    if (!this.slots.has(key)) {
      this.slots.set(key, randomUUID())
    }
    const id = this.slots.get(key)
    if (!id || this.paused.has(key)) {
      throw makeReauthRequiredError()
    }
    return id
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
    load: (url: string) => NativeTokenSet | null
    clear: (url: string) => void
    clearCookies: (url: string) => Promise<boolean>
    liveCookies: (url: string) => Promise<boolean>
    post: Parameters<typeof endNativeLogin>[2]
  }) {
    const cloud = deps.cloud(baseUrl)
    const confirmed = !cloud && endNativeLogin(baseUrl, deps.load, deps.post)
    // Also drop any native (RFC 8252) bearer tokens for this gateway so a
    // logout clears BOTH auth shapes.
    // Clear before awaiting cookie I/O: a pending login/refresh cannot restore
    // logout, and a later login must not be erased when cookie clearing settles.
    try {
      if (!cloud) {
        this.change(baseUrl, false)
      }
    } finally {
      try {
        deps.clear(baseUrl)
      } finally {
        await deps.clearCookies(baseUrl)
      }
    }
    // Report against the SAME liveness notion the Settings indicator uses
    // (AT-or-RT cookie, or a native token) so a logout that left any session
    // behind is reflected as still-connected rather than silently signed-out.
    const connected = (await deps.liveCookies(baseUrl)) || Boolean(deps.load(baseUrl))
    return { ok: true, connected, remoteConfirmed: await confirmed }
  }

  change(url: string, connected: boolean) {
    const key = normalizeRemoteBaseUrl(url)
    const old = this.slots.get(key)
    if (connected) {
      this.paused.delete(key)
      this.slots.set(key, randomUUID())
    } else {
      this.paused.add(key)
    }
    if (old) {
      this.ended({ id: old, paused: !connected })
    }
  }
}

async function endNativeLogin(
  url: string,
  load: (url: string) => NativeTokenSet | null,
  post: (url: string, body: unknown, options: { timeoutMs: number }) => Promise<unknown>
): Promise<boolean> {
  try {
    const tokens = load(url)
    if (!tokens) {
      return false
    }
    const endpoint = new URL('logout', nativeRefreshUrl(url)).href
    const body = { token: tokens.refreshToken || tokens.accessToken, access_token: tokens.accessToken }
    const result = await post(endpoint, body, { timeoutMs: 5000 })
    return (result as { revoked?: boolean })?.revoked === true
  } catch {
    return false
  }
}