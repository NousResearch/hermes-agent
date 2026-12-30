import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { capabilityScoped } from '@/api/client'
import { type McpOAuthFlow, mcpOAuthRpc } from '@/api/mcp'

import {
  type CardSignIn,
  completeMcpDesktopOAuth,
  type CompleteOptions,
  isLoopbackCallbackUri,
  McpOAuthCancelled,
  pinnedCallbackOnBackendHost
} from './mcp-dashboard-oauth'
import { type BrowserHostGlobals, isBrowserHostedDesktop } from './platform'

const defaultSleep = (milliseconds: number) => new Promise<void>(resolve => window.setTimeout(resolve, milliseconds))
const CALLBACK_SEGMENT = '/api/mcp/oauth/callback/'

/** MCP OAuth for whichever host this page runs in.
 *
 *  The browser-hosted Desktop (Webapp) usually runs on a different machine from the gateway and
 *  has no native callback bridge, so a loopback redirect (gateway-hosted or client-hosted) can
 *  never reach it. There the gateway's REST flow is used: it redirects the provider to its own
 *  public callback route. The native app keeps its existing flow. */
export function completeMcpOAuth(options: CompleteOptions): Promise<McpOAuthFlow> {
  return isBrowserHostedDesktop() ? completeMcpBrowserOAuth(options) : completeMcpDesktopOAuth(options)
}

type DesktopApi = Window['hermesDesktop']['api']
type BrowserScope = ReturnType<typeof capabilityScoped>

interface BrowserFlow {
  cancel: (flowId: string) => Promise<unknown>
  poll: (flowId: string) => Promise<McpOAuthFlow>
  start: () => Promise<McpOAuthFlow>
}

interface PollLimits {
  checkCancelled: () => void
  deadline: number
  maxPollFailures: number
  sleep: (milliseconds: number) => Promise<void>
}

interface RelayedTarget {
  base: URL | null
  label: string
}

const flowPath = (flowId: string) => `/api/mcp/oauth/flows/${encodeURIComponent(flowId)}`

function parseHttpUrl(raw: null | string | undefined): null | URL {
  const text = String(raw || '').trim()

  if (!text) {
    return null
  }

  try {
    const parsed = new URL(text)

    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed : null
  } catch {
    return null
  }
}

export function isLoopbackHost(hostname: string): boolean {
  const host = hostname.replace(/^\[|\]$/g, '').toLowerCase()

  return host === '127.0.0.1' || host === 'localhost' || host === '::1'
}

function hasNoCallbackExtras(redirect: URL): boolean {
  return !redirect.username && !redirect.password && !redirect.search && !redirect.hash
}

function servingGatewayBase(): URL {
  const rawBase = String((window as Window & BrowserHostGlobals).__HERMES_BASE_PATH__ ?? '').trim()
  const basePath = rawBase && rawBase !== '/' ? `/${rawBase.replace(/^\/+|\/+$/g, '')}` : ''

  return new URL(`${window.location.origin}${basePath}`)
}

function matchesCallbackTail(pathname: string, prefix: string, serverName: string): boolean {
  if (!pathname.startsWith(prefix)) {
    return false
  }

  const encoded = pathname.slice(prefix.length)

  if (!encoded) {
    return false
  }

  try {
    // Python's urllib.parse.quote(name, safe='') escapes `! ' ( ) *` whereas JS encodeURIComponent
    // leaves them literal; compare decoded server names so both forms match identically.
    return decodeURIComponent(encoded) === serverName
  } catch {
    return false
  }
}

function matchesGatewayCallback(redirect: URL, expectedBase: URL, serverName: string): boolean {
  if (redirect.origin !== expectedBase.origin || !hasNoCallbackExtras(redirect)) {
    return false
  }

  const prefix = `${expectedBase.pathname.replace(/\/+$/, '')}${CALLBACK_SEGMENT}`

  return matchesCallbackTail(redirect.pathname, prefix, serverName)
}

function hasGatewayCallbackPath(redirect: URL, serverName: string): boolean {
  const marker = redirect.pathname.lastIndexOf(CALLBACK_SEGMENT)

  if (marker < 0 || !hasNoCallbackExtras(redirect)) {
    return false
  }

  return matchesCallbackTail(
    redirect.pathname,
    redirect.pathname.slice(0, marker + CALLBACK_SEGMENT.length),
    serverName
  )
}

function sameLoopbackPort(a: URL, b: URL): boolean {
  return a.protocol === b.protocol && isLoopbackHost(a.hostname) && isLoopbackHost(b.hostname) && a.port === b.port
}

/** The saved row's public URL, or `base: null` for a row saved without one. The looser
 *  any-HTTPS-host check is only for that second case: a list that can't be read or lacks the row
 *  stops the flow rather than loosening the check. */
async function relayedConnectionTarget(connectionId: string): Promise<RelayedTarget> {
  const list = window.hermesDesktop.connections?.list
  const registry = list ? await list().catch(() => null) : null
  const row = registry?.connections?.find(entry => entry.id === connectionId)

  if (!row) {
    throw new Error(`Couldn't read saved connection ${connectionId} to check its OAuth callback. Try again.`)
  }

  const parsed = row.url ? parseHttpUrl(row.url) : null

  return { base: parsed && !isLoopbackHost(parsed.hostname) ? parsed : null, label: row.label?.trim() || connectionId }
}

async function validateRelayedCallback(
  redirect: URL,
  redirectUri: string,
  serverName: string,
  scope: BrowserScope
): Promise<void> {
  const target = await relayedConnectionTarget(scope.connectionId!)

  if (isLoopbackHost(redirect.hostname)) {
    if (isLoopbackCallbackUri(redirectUri)) {
      throw new Error(pinnedCallbackOnBackendHost(serverName, redirectUri, scope.profile))
    }

    throw new Error(
      `${serverName} returned a local callback (${redirectUri}) on ${target.label} that this browser cannot reach. Set webapp.public_url on that gateway, or use Hermes Desktop.`
    )
  }

  const valid = target.base
    ? matchesGatewayCallback(redirect, target.base, serverName)
    : redirect.protocol === 'https:' && hasGatewayCallbackPath(redirect, serverName)

  if (!valid) {
    throw new Error(`${serverName} returned an unexpected OAuth callback URL (${redirectUri}) for ${target.label}.`)
  }
}

function validateServingCallback(redirect: URL, redirectUri: string, serverName: string, profile?: string): void {
  const servingBase = servingGatewayBase()
  const browserOnLoopback = isLoopbackHost(window.location.hostname)
  const expectedPrefix = `${servingBase.pathname.replace(/\/+$/, '')}${CALLBACK_SEGMENT}`

  if (isLoopbackHost(redirect.hostname)) {
    if (!browserOnLoopback) {
      if (isLoopbackCallbackUri(redirectUri)) {
        throw new Error(pinnedCallbackOnBackendHost(serverName, redirectUri, profile))
      }

      const expected = `${servingBase.origin}${servingBase.pathname.replace(/\/+$/, '')}`

      throw new Error(
        `${serverName} returned a local callback (${redirectUri}) that this browser cannot reach. Set webapp.public_url to ${expected} so OAuth callbacks return through this Webapp.`
      )
    }

    const loopbackAllowed =
      isLoopbackCallbackUri(redirectUri) ||
      matchesGatewayCallback(redirect, servingBase, serverName) ||
      (sameLoopbackPort(redirect, servingBase) &&
        hasNoCallbackExtras(redirect) &&
        matchesCallbackTail(redirect.pathname, expectedPrefix, serverName))

    if (!loopbackAllowed) {
      throw new Error(`${serverName} returned an unexpected local OAuth callback URL (${redirectUri}).`)
    }

    return
  }

  const publicAllowed =
    matchesGatewayCallback(redirect, servingBase, serverName) ||
    (browserOnLoopback && redirect.protocol === 'https:' && hasGatewayCallbackPath(redirect, serverName))

  if (!publicAllowed) {
    throw new Error(`${serverName} returned an unexpected OAuth callback URL (${redirectUri}).`)
  }
}

async function validateBrowserAuthorizationUrl(
  rawAuthUrl: string,
  serverName: string,
  scope: BrowserScope
): Promise<string> {
  const authUrl = parseHttpUrl(rawAuthUrl)

  if (!authUrl) {
    throw new Error('OAuth server returned an invalid authorization URL')
  }

  const redirects = authUrl.searchParams.getAll('redirect_uri')
  const redirectUri = redirects.length === 1 ? redirects[0] : null
  const redirect = parseHttpUrl(redirectUri)

  if (!redirect || !hasNoCallbackExtras(redirect)) {
    throw new Error('OAuth server did not provide a valid callback URL')
  }

  if (scope.connectionId && scope.connectionId !== LOCAL_CONNECTION_ID) {
    await validateRelayedCallback(redirect, redirectUri!, serverName, scope)
  } else {
    validateServingCallback(redirect, redirectUri!, serverName, scope.profile)
  }

  return authUrl.toString()
}

/** The gateway-hosted flow over REST. */
function restFlow(api: DesktopApi, serverName: string, scope: BrowserScope): BrowserFlow {
  return {
    cancel: flowId => api({ ...scope, path: flowPath(flowId), method: 'DELETE' }),
    poll: flowId => api<McpOAuthFlow>({ ...scope, path: flowPath(flowId) }),
    start: () =>
      api<McpOAuthFlow>({
        ...scope,
        path: `/api/mcp/servers/${encodeURIComponent(serverName)}/auth`,
        method: 'POST',
        timeoutMs: 60_000
      })
  }
}

/** The same flow on a chat card's open operation, which also ends it. */
function cardFlow(card: CardSignIn, serverName: string, scope: BrowserScope): BrowserFlow {
  const rpc = mcpOAuthRpc(scope)

  return {
    cancel: async () => {},
    poll: async flowId => {
      const reply = await rpc<{ error_message?: null | string; status: 'approved' | 'error' | 'pending' }>('poll', {
        name: serverName,
        session_id: flowId
      })

      return {
        authorization_url: null,
        error: reply.error_message ?? null,
        flow_id: flowId,
        server_name: serverName,
        status: reply.status === 'pending' ? 'authorization_required' : reply.status
      }
    },
    start: async () => {
      const { authUrl, flowId } = await card.start()

      return {
        authorization_url: authUrl,
        error: null,
        flow_id: flowId ?? '',
        server_name: serverName,
        status: 'authorization_required'
      }
    }
  }
}

function authorizationOf(started: McpOAuthFlow, needsFlow: boolean): { authUrl: string; flowId: string } {
  if (started.status === 'error') {
    throw new Error(started.error || 'MCP OAuth failed to start')
  }

  if (!started.authorization_url || (needsFlow && !started.flow_id)) {
    throw new Error('OAuth server did not provide an authorization URL')
  }

  return { authUrl: started.authorization_url, flowId: started.flow_id }
}

/** Poll until the gateway reports the flow approved; throws on a provider error, cancel or timeout. */
async function awaitBrowserFlow(flow: BrowserFlow, flowId: string, limits: PollLimits): Promise<McpOAuthFlow> {
  let pollFailures = 0

  for (;;) {
    limits.checkCancelled()

    if (Date.now() >= limits.deadline) {
      throw new Error('Timed out waiting for MCP OAuth authorization')
    }

    let current: McpOAuthFlow | undefined

    try {
      current = await flow.poll(flowId)
      pollFailures = 0
    } catch (error) {
      if (++pollFailures >= limits.maxPollFailures) {
        throw error
      }
    }

    // A cancel during the poll wins over its answer, as in the native flow.
    limits.checkCancelled()

    if (current?.status === 'approved') {
      return current
    }

    if (current?.status === 'error') {
      throw new Error(current.error || 'OAuth authorization failed')
    }

    await limits.sleep(1000)
  }
}

/** Browser-hosted Desktop: the gateway runs the flow and receives the provider's redirect on its
 *  public callback route; this tab only opens the authorization page and polls for the outcome. */
async function completeMcpBrowserOAuth({
  card,
  serverName,
  profile: requestedProfile,
  cancelled,
  sleep = defaultSleep,
  maxPollFailures = 3,
  timeoutMs = 360_000
}: CompleteOptions): Promise<McpOAuthFlow> {
  const deadline = Date.now() + timeoutMs
  const scope = capabilityScoped(requestedProfile)
  const flow = card
    ? cardFlow(card, serverName, scope)
    : restFlow(window.hermesDesktop.api, serverName, scope)
  // Opened now, while the click's user activation lasts; detach opener immediately so the blank
  // same-origin tab never exposes window.opener across the async start round-trip.
  const popup = window.open('', '_blank')

  // No tab means this site's pop-ups are blocked, and a later window.open (the browser's
  // openExternal) without the click's activation would be too: say so before starting a flow.
  if (!popup) {
    throw new Error(
      `Your browser blocked the sign-in tab for ${serverName}. Allow pop-ups for this site, then try again.`
    )
  }

  popup.opener = null

  let flowId: string | undefined
  let approved = false

  const checkCancelled = () => {
    if (cancelled?.()) {
      throw new McpOAuthCancelled()
    }
  }

  try {
    checkCancelled()

    const started = await flow.start()

    flowId = started.flow_id
    checkCancelled()

    const { authUrl, flowId: startedFlowId } = authorizationOf(started, !card)
    const safeAuthUrl = await validateBrowserAuthorizationUrl(authUrl, serverName, scope)

    // A relayed check awaits the saved-connection read; a profile switch meanwhile opens nothing.
    checkCancelled()

    // The user closed the blank tab during startup: that is a cancel, not a reason to reopen it.
    if (popup.closed) {
      throw new McpOAuthCancelled()
    }

    popup.location.href = safeAuthUrl

    if (card && !startedFlowId) {
      approved = true

      return { ...started, authorization_url: safeAuthUrl }
    }

    const current = await awaitBrowserFlow(flow, startedFlowId, { checkCancelled, deadline, maxPollFailures, sleep })

    approved = true

    return { ...current, server_name: serverName, authorization_url: safeAuthUrl, error: null }
  } finally {
    if (!approved) {
      if (!popup.closed) {
        popup.close()
      }

      if (flowId) {
        await flow.cancel(flowId).catch(() => {})
      }
    }
  }
}
