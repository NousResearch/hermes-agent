import { remoteRequestMatchesBaseUrl } from './connection-config'
import { createConnectionFileObserver } from './connection-file-observer'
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
}

interface RemoteRequestDetails {
  id?: number
  url: string
  requestHeaders?: Record<string, string>
}

interface BrowserRequestDetails extends RemoteRequestDetails {
  resourceType: string
  webContentsId?: number
}

type RemoteRequestCallback = (result: { cancel?: boolean; requestHeaders?: Record<string, string> }) => void
type HeaderLookup = (url: string) => Record<string, string> | Promise<Record<string, string>>

export interface RemoteHeaderSource {
  headers?: Record<string, string>
  kind?: string
  url?: string
}

interface SessionLike {
  webRequest?: {
    onBeforeSendHeaders?: (listener: (details: BrowserRequestDetails, callback: RemoteRequestCallback) => void) => void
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

interface HeaderFile<T> {
  file: string
  readObserved: (stamp: string | null) => T
}

function sharingError(error: unknown): boolean {
  const source = error as NodeJS.ErrnoException
  const code = source?.code ?? (source?.cause as NodeJS.ErrnoException | undefined)?.code

  return code === 'EPERM' || code === 'EACCES' || code === 'EBUSY'
}

export function createBrowserHeaderLookup<C, R>(
  config: HeaderFile<C> & { localFallback: () => C },
  registry: HeaderFile<R>,
  resolve: (url: string, config: C, registry: R) => Record<string, string>
) {
  const observe = createConnectionFileObserver(config.file, registry.file)

  async function snapshot(retried: boolean): Promise<[C, R]> {
    // An external writer can replace either file while the other stat waits.
    // Two matching samples bracket a common snapshot. On churn reload both
    // strictly once, rather than applying a mixed pair or retrying indefinitely.
    const [configBefore, registryBefore] = await observe()
    const [configAfter, registryAfter] = await observe()
    const stable = configBefore === configAfter && registryBefore === registryAfter

    let current: C
    try {
      if (typeof configBefore !== 'string') {
        throw configBefore
      }
      if (typeof configAfter !== 'string') {
        throw configAfter
      }
      current = config.readObserved(stable ? configAfter : null)
    } catch (error) {
      // The optional local config can fall back to empty credentials. The
      // registry remains authoritative for remote routes and must be readable.
      if (!retried && sharingError(error)) {
        throw error
      }
      current = config.localFallback()
    }

    return [current, registry.readObserved(stable ? registryAfter : null)]
  }

  return async (url: string) => {
    const [current, saved] = await snapshot(false).catch(async error => {
      if (!sharingError(error)) {
        throw error
      }

      // A file replacement can briefly deny access. Retry the complete
      // snapshot once, never the request itself or an unchecked old token.
      await new Promise<void>(resume => setTimeout(resume, 25))

      return snapshot(true)
    })

    return resolve(url, current, saved)
  }
}

export function attachRemoteRequestHeaderListener(
  sessionLike: SessionLike,
  headersForRequest: HeaderLookup,
  nativeDial?: (details: BrowserRequestDetails) => Record<string, string> | null
) {
  // Chromium carries app-set headers across redirects, so a configured secret
  // injected into one hop rides along to the next. Track the header names we
  // injected per request id: an out-of-scope hop of THAT request gets them
  // stripped, while an unrelated request carrying the same name (even the
  // same value) is left alone.
  const injectedByRequest: InjectedHeadersByRequest = new Map()
  const forget = (details: { id?: number }) => {
    if (details?.id !== undefined) {
      injectedByRequest.delete(details.id)
    }
  }

  sessionLike?.webRequest?.onBeforeSendHeaders?.((details, callback) => {
    const nativeHeaders = details.resourceType === 'webSocket' && nativeDial?.(details)

    if (nativeHeaders) {
      forget(details)
      callback({ requestHeaders: nativeHeaders })

      return
    }

    applyRemoteRequestHeaders(details, callback, headersForRequest, injectedByRequest)
  })

  sessionLike?.webRequest?.onCompleted?.(forget)
  sessionLike?.webRequest?.onErrorOccurred?.(forget)
}

export function createRemoteWsHeaderStore(limit = 100) {
  const headersByUrl = new Map<string, Record<string, string>>()

  const remember = (wsUrl: string, headers: Record<string, string> = {}) => {
    if (!wsUrl) {
      return
    }
    if (Object.keys(headers).length === 0) {
      // A token-based redial can reuse the exact URL after removing its headers.
      headersByUrl.delete(String(wsUrl))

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

  return { headersFor, remember }
}

/** Lower-cased header names this session injected, keyed by webRequest id. */
export type InjectedHeadersByRequest = Map<number, Set<string>>

export function applyRemoteRequestHeaders(
  details: RemoteRequestDetails,
  callback: RemoteRequestCallback,
  headersForRequest: HeaderLookup,
  injectedByRequest: InjectedHeadersByRequest
) {
  const { id } = details
  let headers: ReturnType<HeaderLookup>

  try {
    // Local assets need no credentials, but a redirect still needs its strip.
    headers = /^(?:https?|wss?):/i.test(details.url) ? headersForRequest(details.url) : {}
  } catch {
    if (id !== undefined) {
      injectedByRequest.delete(id)
    }
    callback({ cancel: true })

    return
  }

  if (!(headers instanceof Promise)) {
    finishRequestHeaders(details, callback, headers, injectedByRequest)

    return
  }

  // The copy retains the previous hop's names and identifies this lookup.
  // Completion, cancellation or reuse of the id invalidates that identity.
  const pending = new Set(id === undefined ? undefined : injectedByRequest.get(id))

  if (id !== undefined) {
    injectedByRequest.set(id, pending)
  }

  void headers.then(
    resolved => {
      if (id !== undefined && injectedByRequest.get(id) !== pending) {
        callback({ cancel: true })

        return
      }

      finishRequestHeaders(details, callback, resolved, injectedByRequest)
    },
    () => {
      if (id !== undefined && injectedByRequest.get(id) === pending) {
        injectedByRequest.delete(id)
      }
      callback({ cancel: true })
    }
  )
}

function finishRequestHeaders(
  details: RemoteRequestDetails,
  callback: RemoteRequestCallback,
  headers: Record<string, string>,
  injectedByRequest: InjectedHeadersByRequest
) {
  const headerEntries = Object.entries(headers)
  const tracked = details.id === undefined ? undefined : injectedByRequest.get(details.id)

  if (headerEntries.length === 0 && !tracked?.size) {
    if (details.id !== undefined) {
      injectedByRequest.delete(details.id)
    }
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

    dependencies.rememberHeaders(finalWsUrl, connection.headers)

    return finalWsUrl
  }
}
