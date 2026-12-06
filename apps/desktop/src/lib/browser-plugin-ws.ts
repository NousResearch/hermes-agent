import { LOCAL_CONNECTION_ID, pluginWsPath } from '@hermes/shared'

import type { HermesApiRequest } from '@/global'
import {
  BrowserApiError,
  browserBootstrap,
  BrowserReauthRequiredError,
  endpointUrl
} from '@/lib/browser-transport'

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

function buildCredentialFreePluginWsUrl(basePath: string, targetPath: string, profile?: null | string): string {
  const url = endpointUrl(targetPath, basePath)

  // Credentials travel exclusively in Sec-WebSocket-Protocol, never in the URL,
  // and the WS profile selector must match the profile bound into the minted ticket.
  url.searchParams.delete('token')
  url.searchParams.delete('ticket')
  url.searchParams.delete('relay_ticket')
  url.searchParams.delete('profile')

  const trimmedProfile = profile?.trim()

  if (trimmedProfile) {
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
    const validatedPath = pluginWsPath(payload.pluginId, payload.path)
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

    if (isRelayed && connectionId) {
      mintParams.set('connection_id', connectionId)
    }

    let minted: null | { ticket?: unknown }

    try {
      minted = await api<null | { ticket?: unknown }>({
        method: 'POST',
        path: `/api/webapp/socket-ticket?${mintParams.toString()}`,
        profile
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
