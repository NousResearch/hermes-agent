import { capabilityScoped, type ProfileScope } from '@/api/client'
import { type McpOAuthFlow, mcpOAuthRpc } from '@/api/mcp'

import { isMissingRpcMethod } from './gateway-rpc'
import { hostHas } from './host-capabilities'

/** A chat card's sign-in: the card's open operation mints the link and owns the attempt. */
export interface CardSignIn {
  start: (clientRedirectUri?: string) => Promise<{ authUrl: string; flowId: string }>
}

export interface CompleteOptions {
  /** Set when a chat card starts the sign-in. Ending early then leaves the attempt to the card, whose
   *  Skip and next click end it, so the row stays open for another try. */
  card?: CardSignIn
  serverName: string
  profile?: ProfileScope
  cancelled?: () => boolean
  sleep?: (milliseconds: number) => Promise<void>
  maxPollFailures?: number
  timeoutMs?: number
}

interface OAuthResult {
  ok: boolean
  session_id?: string
  auth_url?: string
  status?: 'pending' | 'approved' | 'error'
  error_message?: string
  tools?: McpOAuthFlow['tools']
}

/** Deliberate cancellation is not an error toast. */
export class McpOAuthCancelled extends Error {
  constructor() {
    super('OAuth cancelled by user')
    this.name = 'McpOAuthCancelled'
  }
}

const defaultSleep = (milliseconds: number) => new Promise<void>(resolve => window.setTimeout(resolve, milliseconds))
const UPDATE_BACKEND = 'Update the Hermes backend to support Desktop MCP OAuth callbacks.'

export function pinnedCallbackOnBackendHost(serverName: string, redirectUri: string | null, profile?: string): string {
  const flag = profile && profile !== 'default' ? `--profile ${profile} ` : ''

  return `${serverName} signs in through its fixed callback ${redirectUri}, which only the machine running the Hermes backend can receive. Run \`hermes ${flag}mcp login ${serverName}\` on that machine, or update the Hermes backend if it predates Desktop MCP OAuth callbacks.`
}

/** The 'local' connection still routes a profile with its own remote/SSH override to that
 *  backend (electron/connection-registry.ts::resolveRegistryLocalRoute), so a backend-owned
 *  loopback callback is reachable from this machine only when the profile's own connection
 *  mode is local too. An unreadable config counts as remote: the caller then explains instead
 *  of opening a browser whose redirect may land on the wrong machine. */
export async function backendOnThisMachine(scope: { connectionId?: string; profile?: string }): Promise<boolean> {
  if (scope.connectionId !== 'local') {
    return false
  }

  const read = window.hermesDesktop.getConnectionConfig

  if (!read) {
    return true
  }

  try {
    return (await read(scope.profile || 'default')).mode === 'local'
  } catch {
    return false
  }
}

export function isLoopbackCallbackUri(redirectUri: string | null): boolean {
  try {
    const redirect = new URL(redirectUri || '')
    const host = redirect.hostname.replace(/^\[|\]$/g, '').toLowerCase()

    return (
      redirect.protocol === 'http:' &&
      ['127.0.0.1', 'localhost', '::1'].includes(host) &&
      Boolean(redirect.port) &&
      Number(redirect.port) !== 0 &&
      redirect.pathname === '/callback' &&
      !redirect.username &&
      !redirect.password &&
      !redirect.search &&
      !redirect.hash
    )
  } catch {
    return false
  }
}

/** Whether the browser comes back to this app's listener: at its own address, or at the same port and path
 *  under the name localhost, which the gateway registers with a provider that refuses 127.0.0.1. */
function returnsToListener(redirectUri: string | null, listenerUri: string): boolean {
  return redirectUri === listenerUri || redirectUri === listenerUri.replace('//127.0.0.1:', '//localhost:')
}

/** openExternal also takes file: and mailto: links; a sign-in page is always a web address. */
function parseAuthorizationUrl(authUrl: string): URL {
  const parsed = new URL(authUrl)

  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new Error('OAuth server returned an invalid authorization URL')
  }

  return parsed
}

function missingMcpBridgeMessage(): string {
  return hostHas('webappCopy')
    ? 'MCP sign-in from a browser on another device is not supported yet. Open Hermes on the computer that runs it, or use the desktop app.'
    : 'Update Hermes Desktop to support MCP OAuth callbacks.'
}

/** The link and flow id: from the chat card's open operation, or from a sign-in of its own. */
async function startSignIn(
  card: CardSignIn | undefined,
  request: (action: 'start', params: Record<string, unknown>) => Promise<OAuthResult>,
  redirectUri?: string
): Promise<{ authUrl?: string; sessionId?: string }> {
  if (card) {
    const started = await card.start(redirectUri)

    return { authUrl: started.authUrl, sessionId: started.flowId }
  }

  const started = await request('start', redirectUri ? { client_redirect_uri: redirectUri } : {})

  return { authUrl: started.auth_url, sessionId: started.session_id }
}

/** Remote gateways require the Desktop callback bridge. An explicitly local
 *  gateway can host its own loopback listener when that capability is absent. */
export async function completeMcpDesktopOAuth({
  card,
  serverName,
  profile,
  cancelled,
  sleep = defaultSleep,
  maxPollFailures = 3,
  timeoutMs = 360_000
}: CompleteOptions): Promise<McpOAuthFlow> {
  const deadline = Date.now() + timeoutMs
  const scope = capabilityScoped(profile)
  const rpc = mcpOAuthRpc(scope)
  const bridge = window.hermesDesktop.mcpOauth

  // A legacy null connection can resolve to a remote registry primary.
  if (!bridge && scope.connectionId !== 'local') {
    throw new Error(missingMcpBridgeMessage())
  }
  let listener: { id: string; redirectUri: string } | undefined
  let sessionId: string | undefined
  let authUrl: string | undefined
  let approved = false
  let closed = false
  let relayError: unknown

  const checkCancelled = () => {
    if (cancelled?.()) {
      throw new McpOAuthCancelled()
    }
  }

  const request = async (action: 'start' | 'poll' | 'callback' | 'cancel', params: Record<string, unknown>) => {
    const result = await rpc<OAuthResult>(action, { name: serverName, ...params })

    if (!result.ok) {
      throw new Error(result.error_message || 'MCP OAuth request failed')
    }

    return result
  }

  try {
    checkCancelled()

    if (bridge) {
      listener = await bridge.listen()
      checkCancelled()
    }

    const started = await startSignIn(card, request, listener?.redirectUri)
    sessionId = started.sessionId
    authUrl = started.authUrl

    // Start may have created a flow while the user cancelled. Keep its id so
    // finally can release it, but do not launch a browser after cancellation.
    checkCancelled()

    if (!sessionId || !authUrl) {
      throw new Error('OAuth server did not provide an authorization URL and session')
    }

    // Pre-relay backends silently ignore unknown start params. Do not open an
    // authorization URL whose DCR/PKCE flow points at a different machine.
    const redirectUri = parseAuthorizationUrl(authUrl).searchParams.get('redirect_uri')

    const relayToDesktop = Boolean(listener && returnsToListener(redirectUri, listener.redirectUri))

    // Pre-registered clients use the backend's configured loopback listener.
    // That is safe only for a local backend: a remote backend cannot receive a
    // browser callback sent to the Desktop machine's loopback interface.
    if (!relayToDesktop && (!isLoopbackCallbackUri(redirectUri) || !(await backendOnThisMachine(scope)))) {
      if (listener && isLoopbackCallbackUri(redirectUri)) {
        // A relay-capable backend keeps a pinned callback (oauth.client_id +
        // redirect_port) because the provider registered exactly that URI.
        throw new Error(pinnedCallbackOnBackendHost(serverName, redirectUri, scope.profile))
      }

      if (listener) {
        throw new Error(UPDATE_BACKEND)
      }

      throw new Error('OAuth server did not provide a local loopback callback URL')
    }

    const flowId = sessionId

    // The backend's own listener takes this redirect. Release the unused Desktop
    // listener now: only wait() arms its timeout, so a renderer that reloads
    // mid-sign-in would otherwise leave it holding one of the bridge's slots.
    if (bridge && listener && !relayToDesktop) {
      const unused = listener
      listener = undefined
      await bridge.cancel(unused.id).catch(() => {})
    }

    if (bridge && listener && relayToDesktop) {
      void bridge
        .wait(listener.id)
        .then(async callback => {
          if (closed || cancelled?.()) {
            return
          }

          if (!callback.state) {
            throw new Error(callback.error || 'OAuth callback did not include state')
          }

          // Omit a null iss: a backend that predates the RFC 9207 relay rejects unknown params (4000).
          const { iss, ...rest } = callback
          await request('callback', { session_id: flowId, ...rest, ...(iss ? { iss } : {}) })
        })
        .catch(error => {
          relayError = error
        })
    }

    // The backend-mode read and listener release above can outlast a cancel.
    checkCancelled()
    await window.hermesDesktop.openExternal(authUrl)
    let pollFailures = 0

    for (;;) {
      checkCancelled()

      if (Date.now() >= deadline) {
        throw new Error('Timed out waiting for MCP OAuth authorization')
      }

      if (relayError) {
        throw relayError
      }

      let current: OAuthResult

      try {
        current = await request('poll', { session_id: flowId })
        pollFailures = 0
      } catch (error) {
        if (++pollFailures >= maxPollFailures) {
          throw error
        }

        await sleep(1000)

        continue
      }

      checkCancelled()

      if (relayError) {
        throw relayError
      }

      if (current.status === 'approved') {
        approved = true

        return {
          flow_id: flowId,
          server_name: serverName,
          status: 'approved',
          authorization_url: authUrl,
          error: null,
          tools: current.tools
        }
      }

      if (current.status === 'error') {
        throw new Error(current.error_message || 'OAuth authorization failed')
      }

      await sleep(1000)
    }
  } catch (error) {
    if (isMissingRpcMethod(error)) {
      throw new Error(UPDATE_BACKEND)
    }

    throw error
  } finally {
    closed = true

    // Stop the native waiter first: its synthetic cancellation is NOT a
    // provider callback and must never race cleanup back onto the gateway.
    if (bridge && listener) {
      await bridge.cancel(listener.id).catch(() => {})
    }

    if (sessionId && !approved && !card) {
      try {
        await request('cancel', { session_id: sessionId })
      } catch (error) {
        // Relay-capable backends predating oauth.cancel can still release a
        // waiting worker with a state-checked denial. No HTTP redirect retry.
        if (isMissingRpcMethod(error) && authUrl) {
          const state = new URL(authUrl).searchParams.get('state')

          if (state) {
            await request('callback', { session_id: sessionId, state, error: 'access_denied' }).catch(() => {})
          }
        }
        // Network cleanup is best-effort; backend callback timeout is bounded.
      }
    }
  }
}
