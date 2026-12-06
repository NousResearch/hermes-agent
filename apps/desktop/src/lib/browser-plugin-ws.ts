import { LOCAL_CONNECTION_ID, normalizeBasePath } from '@hermes/shared'

import type { HermesApiRequest } from '@/global'
import { BrowserApiError, browserBootstrap, BrowserReauthRequiredError } from '@/lib/browser-transport'

export const PLUGIN_WS_PROTOCOL = 'hermes-plugin-v1'
export const PLUGIN_WS_TICKET_PREFIX = 'hermes-plugin-ticket.'

export interface BrowserPluginWsDial {
  protocols: string[]
  url: string
}

export type BrowserPluginWsReply = BrowserPluginWsDial | null | { refused: 'permission' }

interface BrowserPluginWsRequest {
  connectionId?: null | string
  path: string
  pluginId: string
  profile?: null | string
}

function decodedSegment(segment: string): null | string {
  try {
    return decodeURIComponent(segment)
  } catch {
    return null
  }
}

/** Validate and normalize `/api/plugins/<pluginId><path>` inside the plugin namespace.
 *  Mirrors Electron's `pluginWsPath`: refuses traversal, encoded dot/slash/backslash segments,
 *  and double-encoding before any ticket mint or WebSocket dial happens. */
export function browserPluginWsPath(pluginId: unknown, path: unknown): string {
  if (typeof pluginId !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(pluginId) || pluginId.includes('..')) {
    throw new Error('Invalid plugin id')
  }

  const prefix = `/api/plugins/${pluginId}/`

  const parsed =
    typeof path === 'string' &&
    path.startsWith('/') &&
    path.length <= 2048 &&
    !/[#\\]/.test(path) &&
    !path
      .split('?', 1)[0]
      .split('/')
      .some(segment => {
        const decoded = decodedSegment(segment)

        return decoded === null || decoded === '.' || decoded === '..' || /[/\\%]/.test(decoded)
      })
      ? new URL(`${prefix.slice(0, -1)}${path}`, 'ws://plugin.invalid')
      : null

  if (!parsed?.pathname.startsWith(prefix)) {
    throw new Error('Invalid plugin socket path')
  }

  return `${parsed.pathname}${parsed.search}`
}

function buildCredentialFreePluginWsUrl(basePath: string, targetPath: string, profile?: null | string): string {
  const normalizedBase = normalizeBasePath(basePath)
  const url = new URL(`${normalizedBase}${targetPath}`, window.location.origin)

  if (url.origin !== window.location.origin) {
    throw new Error('Hermes plugin socket paths must remain on the Webapp origin')
  }

  // Credentials travel exclusively in Sec-WebSocket-Protocol, never in the URL.
  url.searchParams.delete('token')
  url.searchParams.delete('ticket')
  url.searchParams.delete('relay_ticket')

  const trimmedProfile = profile?.trim()

  if (trimmedProfile && !url.searchParams.has('profile')) {
    url.searchParams.set('profile', trimmedProfile)
  }

  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'

  return url.toString()
}

function isWebappSurface(): boolean {
  return (window as Window & { __HERMES_UI_SURFACE__?: string }).__HERMES_UI_SURFACE__ === 'webapp'
}

/** Browser-hosted plugin WebSocket ticket minter: fetches a single-use scoped ticket via
 *  `POST /api/webapp/socket-ticket` and returns `{ url, protocols }` so the credential rides
 *  `Sec-WebSocket-Protocol` and never the URL. Returns `null` when the gateway does not support
 *  plugin tickets (400/404) so consumers stay cleanly on their HTTP polling fallback. */
export function createBrowserPluginWsUrl({
  api
}: {
  api: <T>(request: HermesApiRequest) => Promise<T>
}): (payload: BrowserPluginWsRequest) => Promise<BrowserPluginWsReply> {
  return async payload => {
    const validatedPath = browserPluginWsPath(payload.pluginId, payload.path)
    const connectionId = payload.connectionId?.trim() || null
    const isRelayed = Boolean(connectionId && connectionId !== LOCAL_CONNECTION_ID)

    if (isRelayed && !isWebappSurface()) {
      return null
    }

    const basePath = browserBootstrap()?.basePath ?? ''
    const profile = payload.profile?.trim() || null

    const mintParams = new URLSearchParams({
      plugin: payload.pluginId,
      socket: isRelayed ? 'relay' : 'plugin'
    })

    let minted: null | { ticket?: unknown }

    try {
      minted = await api<null | { ticket?: unknown }>({
        method: 'POST',
        path: `/api/webapp/socket-ticket?${mintParams.toString()}`,
        profile: isRelayed ? undefined : profile
      })
    } catch (error) {
      if (error instanceof BrowserReauthRequiredError) {
        return null
      }

      if (error instanceof BrowserApiError) {
        // Older gateway or non-Webapp surface without `socket=plugin` (400/404), or unauthenticated (401):
        // stay cleanly on HTTP polling instead of spinning retries.
        if (error.status === 400 || error.status === 401 || error.status === 404) {
          return null
        }

        if (error.status === 403) {
          return { refused: 'permission' }
        }
      }

      throw error
    }

    const ticket = typeof minted?.ticket === 'string' ? minted.ticket.trim() : ''

    if (!ticket) {
      return null
    }

    const targetPath = isRelayed ? `/api/relay/${encodeURIComponent(connectionId!)}${validatedPath}` : validatedPath

    return {
      protocols: [PLUGIN_WS_PROTOCOL, `${PLUGIN_WS_TICKET_PREFIX}${ticket}`],
      url: buildCredentialFreePluginWsUrl(basePath, targetPath, profile)
    }
  }
}
