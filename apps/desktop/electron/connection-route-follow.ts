import { isGatewayAuthRejection, normalizeRemoteBaseUrl, normAuthMode } from './connection-config'
import { applyConnectionConfigAtomically } from './connection-config-apply'
import { type ConnectionRegistry, type RegistryConnection, upsertConnection } from './connection-registry'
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

/** Header names ignore case, and the two files may spell one differently. */
const headersByName = (headers: unknown): Map<string, [string, unknown]> =>
  new Map(Object.entries(headers ?? {}).map(header => [header[0].toLowerCase(), header]))

const sameJson = (a: unknown, b: unknown): boolean => JSON.stringify(a ?? null) === JSON.stringify(b ?? null)

/**
 * connection.json after a saved gateway was added or edited, or null when it stays as it is. Boot dials
 * connection.json before the saved list, so a token saved only in the list never reached the next launch
 * (#152260, #167625). Only what the edit changed is carried: Settings may have saved newer credentials to
 * connection.json alone. A switch to a sign-in is not carried; the route's token keeps working until Apply.
 */
export function routeAfterEdit(
  config: Config,
  before: RegistryConnection | undefined,
  after: RegistryConnection,
  encode: RouteIo['encode']
): Config | null {
  if (config?.mode !== 'remote' || !isGatewayAt(after, config.remote?.url)) {
    return null
  }

  const remote = { ...config.remote }
  const was = before && isGatewayAt(before, after.url) ? before : undefined
  const newToken = holdsToken(after) && !(was && holdsToken(was) && sameJson(was.token, after.token))
  const token = newToken ? encode(after.token) : null

  if (newToken && !token) {
    throw new Error('the saved token cannot be read right now')
  }

  // The route keeps its own copy of a secret the edit left alone, or that cannot be read right now.
  const carried = (from: unknown, to: unknown, current: unknown) =>
    !newToken && current && sameJson(from, to) ? current : (encode(to) ?? current ?? to)

  if (newToken) {
    Object.assign(remote, { authMode: 'token', token })
  }

  if (newToken || !sameJson(was?.headers, after.headers)) {
    const [listed, saved, current] = [was?.headers, after.headers, config.remote.headers].map(headersByName)
    // A header the list never had is the route's own. A new token goes with exactly the headers saved beside it.
    const own = newToken ? [] : [...current].filter(([key]) => !listed.has(key) && !saved.has(key))

    const updated = [...saved].map(
      ([key, [name, value]]) =>
        [key, [name, carried(listed.get(key)?.[1], value, current.get(key)?.[1])] as const] as const
    )

    const headers = Object.fromEntries([...own, ...updated].map(([, header]) => header))

    delete remote.headers
    Object.assign(remote, Object.keys(headers).length ? { headers } : {})
  }

  return sameJson(remote, config.remote) ? null : { ...config, remote }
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
  const nextConfig = routeAfterEdit(config, before, entry, io.encode)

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

/** Another writer (the Webapp) added or edited a saved gateway: carry its credentials to the app-global route. */
export function followEditedGateway(
  before: ConnectionRegistry,
  after: ConnectionRegistry,
  connectionId: string,
  io: RouteIo
): void {
  const [was, now] = [before, after].map(({ connections }) => connections.find(({ id }) => id === connectionId))

  try {
    const next = now && routeAfterEdit(io.readConfig(), was, now, io.encode)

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
    hasSignIn: (url: string) => Promise<boolean>
    verify: (connection: T) => Promise<unknown>
    log: RouteIo['log']
  }
): Promise<T & { connectionId?: string }> {
  const saved =
    route.source === 'settings' && route.kind === 'remote' && route.authMode === 'oauth'
      ? savedTokenGateway(registry, route.url)
      : undefined

  // Before the dial: a refused sign-in may be erased by it.
  if (!saved || (await io.hasSignIn(normalizeRemoteBaseUrl(route.url)))) {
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
