import { remoteRequestMatchesBaseUrl } from './connection-config'
import { registryGatewayWsUrl } from './plugin-profile-routes'

export interface RegistryGatewayWsConnection {
  authMode: string
  baseUrl: string
  wsUrl: string
  headers?: Record<string, string>
  profile?: null | string
  sharedRemote?: boolean
}

interface RegistryGatewayWsUrlDependencies {
  ensureBackend: (connectionId: unknown, profile: unknown) => Promise<RegistryGatewayWsConnection>
  /** *wake*: the user's own open of a Hermes Cloud machine, which waits out its cold start. */
  mintTicket: (baseUrl: string, headers?: Record<string, string>, wake?: boolean) => Promise<string>
  buildTicketUrl: (baseUrl: string, ticket: string) => string
  rememberHeaders: (wsUrl: string, headers?: Record<string, string>) => void
  /** Remember the exact WebSocket URL main handed to the renderer (auth-proxy cookie allowlist). */
  rememberIssuedUrl?: (wsUrl: string) => void
}

interface RemoteRequestDetails {
  id?: number
  url: string
  requestHeaders?: Record<string, string>
}

type RemoteRequestCallback = (result: { requestHeaders?: Record<string, string> }) => void

export interface RemoteHeaderSource {
  headers?: Record<string, string>
  kind?: string
  url?: string
}

interface SessionLike {
  webRequest?: {
    onBeforeSendHeaders?: (listener: (details: RemoteRequestDetails, callback: RemoteRequestCallback) => void) => void
    onCompleted?: (listener: (details: { id?: number }) => void) => void
    onErrorOccurred?: (listener: (details: { id?: number }) => void) => void
  }
}

/**
 * Header blocks that Chromium (login window, renderer WS) may attach to a
 * remote gateway request. Registry Connections are the live source; the v1
 * single-remote block is fallback. Longer base URLs win so a path-prefixed
 * gateway is not shadowed by its origin sibling.
 *
 * Values arrive already sanitized: decryptRemoteHeaders in main.ts strips
 * CR/LF on the single decrypt funnel, so there is no second normalizer here.
 */
export function collectRemoteHeaderSources(input: {
  connections?: RemoteHeaderSource[]
  v1Remote?: null | RemoteHeaderSource
}): RemoteHeaderSource[] {
  const sources: RemoteHeaderSource[] = []

  for (const connection of input.connections || []) {
    if (connection.kind && connection.kind !== 'remote' && connection.kind !== 'cloud') {
      continue
    }

    if (!connection.url || !connection.headers || Object.keys(connection.headers).length === 0) {
      continue
    }

    sources.push({ headers: connection.headers, url: connection.url })
  }

  if (input.v1Remote?.url && input.v1Remote.headers && Object.keys(input.v1Remote.headers).length > 0) {
    sources.push({
      headers: input.v1Remote.headers,
      url: input.v1Remote.url
    })
  }

  return sources.sort((a, b) => String(b.url || '').length - String(a.url || '').length)
}

export function resolveRemoteRequestHeaders(
  requestUrl: string,
  options: { exactHeaders?: Record<string, string>; sources?: RemoteHeaderSource[] } = {}
): Record<string, string> {
  const exact = options.exactHeaders || {}

  if (Object.keys(exact).length > 0) {
    return exact
  }

  for (const source of options.sources || []) {
    if (!source.url || !source.headers) {
      continue
    }

    if (Object.keys(source.headers).length > 0 && remoteRequestMatchesBaseUrl(requestUrl, source.url)) {
      return source.headers
    }
  }

  return {}
}

export function formatLoadUrlExtraHeaders(headers: Record<string, string> = {}): string {
  return Object.entries(headers)
    .map(([name, value]) => `${name}: ${value}`)
    .join('\n')
}

export function oauthLoginLoadUrlOptions(headers: Record<string, string> = {}): { extraHeaders?: string } {
  const extraHeaders = formatLoadUrlExtraHeaders(headers)

  return extraHeaders ? { extraHeaders } : {}
}

export function attachRemoteRequestHeaderListener(
  sessionLike: SessionLike,
  headersForRequest: (requestUrl: string) => Record<string, string>
) {
  // Chromium carries app-set headers across redirects, so a configured secret
  // injected into one hop rides along to the next. Track the header names we
  // injected per request id: an out-of-scope hop of THAT request gets them
  // stripped, while an unrelated request carrying the same name (even the
  // same value) is left alone.
  const injectedByRequest: InjectedHeadersByRequest = new Map()

  sessionLike?.webRequest?.onBeforeSendHeaders?.((details, callback) => {
    applyRemoteRequestHeaders(details, callback, headersForRequest, injectedByRequest)
  })

  const forget = (details: { id?: number }) => {
    if (details?.id !== undefined) {
      injectedByRequest.delete(details.id)
    }
  }

  sessionLike?.webRequest?.onCompleted?.(forget)
  sessionLike?.webRequest?.onErrorOccurred?.(forget)
}

export function createRemoteWsHeaderStore(limit = 100) {
  const headersByUrl = new Map<string, Record<string, string>>()
  const issuedUrls = new Set<string>()

  const remember = (wsUrl: string, headers: Record<string, string> = {}) => {
    if (!wsUrl || Object.keys(headers).length === 0) {
      return
    }

    headersByUrl.set(String(wsUrl), headers)

    while (headersByUrl.size > limit) {
      const oldest = headersByUrl.keys().next().value

      if (!oldest) {
        break
      }

      headersByUrl.delete(oldest)
    }
  }

  const headersFor = (requestUrl: string): Record<string, string> => {
    const key = String(requestUrl)
    const headers = headersByUrl.get(key)

    if (!headers) {
      return {}
    }

    headersByUrl.delete(key)
    headersByUrl.set(key, headers)

    return headers
  }

  const rememberIssuedUrl = (wsUrl: string) => {
    if (!wsUrl) {
      return
    }

    const key = String(wsUrl)

    issuedUrls.delete(key)
    issuedUrls.add(key)

    while (issuedUrls.size > limit) {
      const oldest = issuedUrls.values().next().value

      if (!oldest) {
        break
      }

      issuedUrls.delete(oldest)
    }
  }

  const isIssuedUrl = (wsUrl: string): boolean => {
    const key = String(wsUrl)

    if (!issuedUrls.has(key)) {
      return false
    }

    issuedUrls.delete(key)
    issuedUrls.add(key)

    return true
  }

  return { headersFor, isIssuedUrl, remember, rememberIssuedUrl }
}

/** Lower-cased header names this session injected, keyed by webRequest id. */
export type InjectedHeadersByRequest = Map<number, Set<string>>

export function applyRemoteRequestHeaders(
  details: RemoteRequestDetails,
  callback: RemoteRequestCallback,
  headersForRequest: (requestUrl: string) => Record<string, string>,
  injectedByRequest: InjectedHeadersByRequest
) {
  const headers = headersForRequest(details.url)
  const headerEntries = Object.entries(headers)
  const tracked = details.id === undefined ? undefined : injectedByRequest.get(details.id)

  if (headerEntries.length === 0 && !tracked) {
    callback({})

    return
  }

  // Names to drop from the outgoing request: whatever an earlier hop of this
  // request had injected (it may be out of scope now) plus the names we are
  // about to set (so a differently-cased copy does not survive alongside).
  const strip = new Set(tracked)
  const requestHeaders: Record<string, string> = {}

  for (const [name, value] of headerEntries) {
    strip.add(name.toLowerCase())
    requestHeaders[name] = value
  }

  const outgoing: Record<string, string> = {}

  for (const [name, value] of Object.entries(details.requestHeaders || {})) {
    if (!strip.has(name.toLowerCase())) {
      outgoing[name] = value
    }
  }

  if (details.id !== undefined) {
    if (headerEntries.length > 0) {
      injectedByRequest.set(details.id, new Set(headerEntries.map(([name]) => name.toLowerCase())))
    } else {
      injectedByRequest.delete(details.id)
    }
  }

  callback({ requestHeaders: { ...outgoing, ...requestHeaders } })
}

/**
 * The store's automatic dial of a connection (`wake: false`: a redial after the local gateway
 * restarted, a nudge) never wakes a sleeping Hermes Cloud machine: it is refused before any
 * backend probe or ws-ticket mint reaches the machine, unless the machine listing confirms it
 * awake (*asleep*, the roster's own rule). The user's open (`wake: true`) and callers that name
 * no intent dial as before.
 */
interface CloudDialRow {
  id: string
  cloudAccountId?: string
  cloudMachineId?: string
}

export async function refuseAutomaticDialWhileAsleep(
  payload: unknown,
  rows: CloudDialRow[],
  asleep: (row: CloudDialRow) => Promise<boolean>
): Promise<void> {
  const { connectionId, wake } = payload && typeof payload === 'object' ? (payload as any) : ({} as any)
  const row = rows.find(entry => entry.id === connectionId)

  if (wake === false && row && (await asleep(row))) {
    throw new Error(`The Hermes Cloud machine "${connectionId}" is asleep; open it to wake it.`)
  }
}

export function createRegistryGatewayWsUrlHandler(dependencies: RegistryGatewayWsUrlDependencies) {
  return async (payload: unknown): Promise<string> => {
    const { connectionId, profile, wake } = payload && typeof payload === 'object' ? (payload as any) : ({} as any)
    const connection = await dependencies.ensureBackend(connectionId, profile)
    let wsUrl = connection.wsUrl

    if (connection.authMode === 'oauth') {
      const ticket = await dependencies.mintTicket(connection.baseUrl, connection.headers, wake === true)
      wsUrl = dependencies.buildTicketUrl(connection.baseUrl, ticket)
    }

    const finalWsUrl = registryGatewayWsUrl(connection, wsUrl)

    dependencies.rememberIssuedUrl?.(finalWsUrl)
    dependencies.rememberHeaders(finalWsUrl, connection.headers)

    return finalWsUrl
  }
}
