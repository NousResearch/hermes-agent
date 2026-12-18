import { protocol } from 'electron'

import {
  fetchPluginFrameBackend,
  PLUGIN_FRAME_PROTOCOL,
  PLUGIN_FRAME_RESPONSE_HEADERS,
  pluginFrameApiPath,
  type PluginFrameBackendDescriptor
} from './plugin-frame-backend'

export interface RegisterPluginFrameProtocolDeps<Connection extends PluginFrameBackendDescriptor> {
  ensureBackend: (
    profile: string | null,
    opts: { request: { method: string; path: string } }
  ) => Promise<Connection>
  fetchFrameBackend: (
    descriptor: Connection,
    path: string
  ) => Promise<{ body: Buffer; headers: Record<string, string | string[] | undefined>; status: number }>
  forgetLocalGatewayDescriptor: (
    profile: string | null,
    request?: { method: string; path: string }
  ) => void | Promise<void>
  namespacePath: (pluginId: unknown, path: unknown) => string
  profileRouteOptions: (profile: string | null, request: { method: string; path: string }) => any
  readActiveDesktopProfile: () => string | null
  redialLocalGateway: <Endpoint, TResult>(deps: {
    ensure: () => Promise<Endpoint>
    forget: (failed: Endpoint) => void | Promise<void>
    use: (endpoint: Endpoint) => Promise<TResult>
  }) => Promise<TResult>
  rememberLog: (chunk: string) => void
  resolveProfileApiRequest: (
    profile: string | null,
    path: string,
    options: any
  ) => { backendProfile: string | null; requestPath: string }
}

/** Serve `hermes-plugin://`: gate the URL, dial the profile-routed backend
 *  exactly as the renderer's `pluginRest` would (same routing table, same
 *  ensure/redial/forget cycle, same grant-per-attempt auth), and hand the
 *  frame the upstream bytes with the allowlisted headers. Every refusal is
 *  an honest status — 403 namespace gate, 405 method, 502 transport — and
 *  only request-derived text goes to the guest; the detail lands in the log. */
export function registerPluginFrameProtocol<Connection extends PluginFrameBackendDescriptor>(
  deps: RegisterPluginFrameProtocolDeps<Connection>
): void {
  protocol.handle(PLUGIN_FRAME_PROTOCOL, async request => {
    const refuse = (status: number, publicMessage: string, detail = publicMessage): Response => {
      deps.rememberLog(`[hermes-plugin frame] ${status} ${request.url.slice(0, 300)}: ${detail.slice(0, 500)}`)

      return new Response(publicMessage, {
        status,
        headers: { 'Content-Type': 'text/plain; charset=utf-8' }
      })
    }

    if (request.method !== 'GET') {
      return refuse(405, 'Method Not Allowed')
    }

    let apiPath: string

    try {
      apiPath = pluginFrameApiPath(request.url, deps.namespacePath)
    } catch (error) {
      // Gate refusals are derived from the request itself — safe to show.
      return refuse(403, error instanceof Error ? error.message : 'Forbidden')
    }

    try {
      // The same scope ladder as the v1 `hermes:api` route: the active
      // profile's routed backend (profile query added when the route asks
      // for one), then ensure/redial/forget around one raw GET.
      const profile = deps.readActiveDesktopProfile()
      const apiRoute = deps.resolveProfileApiRequest(
        profile,
        apiPath,
        deps.profileRouteOptions(profile, { method: 'GET', path: apiPath })
      )
      const ensureOpts = { request: { method: 'GET', path: apiPath } }
      const send = (connection: Connection) => deps.fetchFrameBackend(connection, apiRoute.requestPath)
      const connection = await deps.ensureBackend(apiRoute.backendProfile, ensureOpts)
      const upstream = connection.gatewayEndpoint
        ? await deps.redialLocalGateway({
            ensure: () => deps.ensureBackend(apiRoute.backendProfile, ensureOpts),
            forget: () => deps.forgetLocalGatewayDescriptor(apiRoute.backendProfile, ensureOpts.request),
            use: send
          })
        : await send(connection)

      const headers = new Headers()

      for (const name of PLUGIN_FRAME_RESPONSE_HEADERS) {
        const value = upstream.headers[name]

        if (value) {
          headers.set(name, Array.isArray(value) ? value.join(', ') : value)
        }
      }

      // 204/205/304 responses must not carry a body (Response forbids it);
      // the browser's conditional asset requests land here via ETag.
      const bodyless = upstream.status === 204 || upstream.status === 205 || upstream.status === 304

      // Fresh Uint8Array, not the raw Buffer: BodyInit's ArrayBufferView is
      // typed over ArrayBuffer and Buffer's ArrayBufferLike does not match.
      return new Response(bodyless ? null : new Uint8Array(upstream.body), { status: upstream.status, headers })
    } catch (error) {
      return refuse(502, 'Bad Gateway', error instanceof Error ? error.message : String(error))
    }
  })
}

export { fetchPluginFrameBackend }
