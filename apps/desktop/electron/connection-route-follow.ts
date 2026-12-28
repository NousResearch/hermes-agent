import { isGatewayAuthRejection, normalizeRemoteBaseUrl, normAuthMode } from './connection-config'
import { applyConnectionConfigAtomically } from './connection-config-apply'
import {
  connectionDialFieldsChanged,
  type ConnectionRegistry,
  type RegistryConnection,
  upsertConnection
} from './connection-registry'
import type { DesktopRemoteRoute } from './desktop-remote-route'

type Config = Record<string, any>
type UrlRoute = Exclude<DesktopRemoteRoute, { kind: 'ssh' }>

interface RouteIo {
  readConfig: () => Config
  writeConfig: (config: Config) => void
  /** Encode a saved secret the way Desktop stores its own: throws if it may not, null if it cannot be read. */
  encode: (secret: unknown) => unknown
  log: (message: string) => void
}

const urlKey = (url: unknown): string => {
  try {
    return normalizeRemoteBaseUrl(url)
  } catch {
    return ''
  }
}

const isGatewayAt = (entry: RegistryConnection, url: unknown): boolean =>
  entry.kind === 'remote' && Boolean(urlKey(url)) && urlKey(entry.url) === urlKey(url)

const holdsToken = (entry: RegistryConnection): boolean =>
  normAuthMode(entry.authMode) === 'token' && Boolean(entry.token)

/**
 * connection.json with the saved gateway's session token and headers, or null when it names another
 * gateway. Boot dials connection.json before the saved list, so a token saved only in the list never
 * reached the next launch (#152260, #167625). A switch to a sign-in is not carried: the route's own token
 * keeps working until Apply.
 */
export function routeFollowingGateway(
  config: Config,
  entry: RegistryConnection,
  encode: RouteIo['encode']
): Config | null {
  if (config?.mode !== 'remote' || !isGatewayAt(entry, config.remote?.url)) {
    return null
  }

  const { headers: _headers, ...remote } = config.remote
  const headers = Object.entries(entry.headers ?? {}).map(([name, value]) => [name, encode(value)])
  const token = holdsToken(entry) ? encode(entry.token) : undefined

  // null: a secret that cannot be read right now. Keep what the route has.
  if (token === null || headers.some(([, value]) => !value)) {
    return null
  }

  return {
    ...config,
    remote: {
      ...remote,
      ...(token ? { authMode: 'token', token } : {}),
      ...(headers.length ? { headers: Object.fromEntries(headers) } : {})
    }
  }
}

/** The route after an edit, or null when it stays as it is. */
function editedRoute(
  before: RegistryConnection | undefined,
  after: RegistryConnection,
  config: Config,
  io: RouteIo
): Config | null {
  // Settings may have saved a newer sign-in to connection.json alone, so a rename carries nothing.
  return before && !connectionDialFieldsChanged(before, after) ? null : routeFollowingGateway(config, after, io.encode)
}

/**
 * Save a gateway to the list, and its credentials to the app-global route when that names the same gateway.
 * Both or neither: a refusal to store a secret reaches the editor, which can ask to save it as plain text.
 */
export async function saveGatewayEdit(
  entry: RegistryConnection,
  registry: ConnectionRegistry,
  io: RouteIo & { writeRegistry: (registry: ConnectionRegistry) => void }
): Promise<void> {
  const nextRegistry = upsertConnection(registry, entry)
  const before = registry.connections.find(connection => connection.id === entry.id)
  const config = io.readConfig()
  const nextConfig = editedRoute(before, entry, config, io)

  if (!nextConfig) {
    io.writeRegistry(nextRegistry)

    return
  }

  await applyConnectionConfigAtomically({
    previousConfig: config,
    previousRegistry: registry,
    nextConfig,
    nextRegistry,
    writeConfig: io.writeConfig,
    writeRegistry: io.writeRegistry,
    apply: async () => undefined
  })
}

/** Another writer (the Webapp) edited a saved gateway: carry its credentials to the app-global route. */
export function followEditedGateway(
  before: ConnectionRegistry,
  after: ConnectionRegistry,
  connectionId: string,
  io: RouteIo
): void {
  const [was, now] = [before, after].map(({ connections }) => connections.find(({ id }) => id === connectionId))

  try {
    const next = was && now && editedRoute(was, now, io.readConfig(), io)

    if (next) {
      io.writeConfig(next)
    }
  } catch (error) {
    io.log(`[connections] could not update connection.json: ${(error as Error).message}`)
  }
}

/** The one saved gateway at this address (the primary, when rows repeat it), if it holds a token. */
function savedTokenGateway(registry: ConnectionRegistry, url: string): RegistryConnection | undefined {
  const matches = registry.connections.filter(connection => isGatewayAt(connection, url))
  const entry = matches.find(({ id }) => id === registry.primary) ?? (matches.length === 1 ? matches[0] : undefined)

  return entry && holdsToken(entry) ? entry : undefined
}

/**
 * Dial a URL route. When the app-global route asks for a sign-in Desktop does not hold, the gateway refuses
 * it, and the saved list has a working token for the same address, use that token: files written before
 * edits were carried over disagree this way. For this dial only, so nothing the user chose is lost.
 */
export async function dialUrlRoute<T extends object>(
  route: UrlRoute,
  registry: ConnectionRegistry,
  io: {
    dial: (route: UrlRoute) => Promise<T>
    hasSignIn: (url: string) => boolean
    verify: (connection: T) => Promise<unknown>
    log: RouteIo['log']
  }
): Promise<T & { connectionId?: string }> {
  const saved =
    route.source === 'settings' && route.kind === 'remote' && route.authMode === 'oauth'
      ? savedTokenGateway(registry, route.url)
      : undefined

  // Before the dial: a refused sign-in may be erased by it.
  if (!saved || io.hasSignIn(route.url)) {
    return io.dial(route)
  }

  try {
    return await io.dial(route)
  } catch (refusal) {
    if (!isGatewayAuthRejection(refusal)) {
      throw refusal
    }

    const connection = await io
      .dial({ ...route, authMode: 'token', headers: saved.headers, token: saved.token })
      .catch(() => Promise.reject(refusal))

    try {
      await io.verify(connection)
    } catch (error) {
      // An unreachable gateway stays retryable; only a refused token leaves the sign-in to fix.
      throw isGatewayAuthRejection(error) ? refusal : error
    }

    io.log(`[connections] not signed in to "${saved.label}"; using the session token saved for it`)

    return { ...connection, connectionId: saved.id }
  }
}
