import http from 'node:http'
import https from 'node:https'

// Custom scheme for a plugin's OWN backend document (its panel) and that
// document's relative assets: `hermes-plugin://<pluginId>/<path>` resolves to
// `/api/plugins/<pluginId>/<path>` on the routed backend, with the native
// grant main attaches — the guest page never sees a credential.
export const PLUGIN_FRAME_PROTOCOL = 'hermes-plugin'

/** Response headers a plugin frame document may see from its backend — an
 *  allowlist. The upstream response also carries transport plumbing
 *  (set-cookie, www-authenticate, gateway/session headers) that must never
 *  reach guest content: content metadata passes, credentials do not. */
export const PLUGIN_FRAME_RESPONSE_HEADERS = [
  'cache-control',
  'content-disposition',
  'content-language',
  'content-security-policy',
  'content-type',
  'etag',
  'last-modified',
  'location'
] as const

export interface PluginFrameBackendDescriptor {
  authMode?: string
  baseUrl: string
  gatewayEndpoint?: unknown
  headers?: Record<string, string>
  token?: null | string
}

export interface PluginFrameTransportDeps<Descriptor extends PluginFrameBackendDescriptor = PluginFrameBackendDescriptor> {
  ensureNativeAccessToken: (baseUrl: string) => Promise<null | string>
  headersForRemoteRequest: (url: string) => Record<string, string>
  jsonAgentFor: (protocol: string) => http.Agent | https.Agent
  launchHome: string
  nativeGatewayHttpHeaders: (
    descriptor: Descriptor,
    url: string,
    launchHome: string,
    method: string
  ) => Promise<Record<string, string>>
  requestTimeoutMs: number
}

/** `hermes-plugin://<pluginId>/<path>` → the backend path under that plugin's
 *  own namespace, or a refusal. Re-applies `pluginWsPath` — the exact
 *  namespace gate the plugin WS grant mint already runs — because the
 *  renderer's own check is never the only thing between a URL and another
 *  plugin's API. The fragment stays with the guest document (hash routing)
 *  and never reaches the network. */
export function pluginFrameApiPath(
  rawUrl: string,
  namespacePath: (pluginId: unknown, path: unknown) => string
): string {
  const url = new URL(rawUrl)

  if (url.protocol !== `${PLUGIN_FRAME_PROTOCOL}:`) {
    throw new Error('Invalid plugin frame URL scheme')
  }

  return namespacePath(url.host, `${url.pathname || '/'}${url.search}`)
}

/** GET one path off a resolved backend descriptor, byte-faithful. A frame
 *  needs the document's own bytes with its own content-type (HTML panel, JS,
 *  CSS), so this reads the stream untouched. Auth is main's, never the
 *  page's: the native gateway grant is minted inside the attempt (one grant
 *  authorizes exactly one request) the same way plugin REST does; token
 *  backends ride the session-token header and OAuth backends a native
 *  bearer. `Accept-Encoding: identity` keeps body and content-type in step
 *  — Chromium decodes nothing it was not given. No redirect is followed
 *  here: a 3xx passes to the frame's own navigation, without our headers. */
export async function fetchPluginFrameBackend<Descriptor extends PluginFrameBackendDescriptor>(
  descriptor: Descriptor,
  path: string,
  deps: PluginFrameTransportDeps<Descriptor>
): Promise<{ body: Buffer; headers: Record<string, string | string[] | undefined>; status: number }> {
  const url = `${descriptor.baseUrl}${path}`
  const parsed = new URL(url)

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported Hermes backend URL protocol: ${parsed.protocol}`)
  }

  let authHeaders: Record<string, string>

  if (descriptor.gatewayEndpoint) {
    authHeaders = await deps.nativeGatewayHttpHeaders(descriptor, url, deps.launchHome, 'GET')
  } else if (descriptor.authMode === 'oauth') {
    const bearer = await deps.ensureNativeAccessToken(descriptor.baseUrl)

    if (!bearer) {
      throw new Error('OAuth backend has no native access token for the plugin frame')
    }

    authHeaders = { Authorization: `Bearer ${bearer}` }
  } else {
    authHeaders = { 'X-Hermes-Session-Token': descriptor.token ?? '' }
  }

  return new Promise((resolve, reject) => {
    const client = parsed.protocol === 'https:' ? https : http
    const req = client.request(
      parsed,
      {
        agent: deps.jsonAgentFor(parsed.protocol),
        method: 'GET',
        headers: {
          ...deps.headersForRemoteRequest(url),
          ...(descriptor.headers || {}),
          Accept: '*/*',
          'Accept-Encoding': 'identity',
          ...authHeaders
        }
      },
      res => {
        const chunks: Buffer[] = []

        res.on('error', reject)
        res.on('data', chunk => chunks.push(chunk))
        res.on('end', () =>
          resolve({
            body: Buffer.concat(chunks),
            headers: res.headers,
            status: res.statusCode || 502
          })
        )
      }
    )

    req.on('error', reject)
    req.setTimeout(deps.requestTimeoutMs, () => {
      req.destroy(new Error(`Timed out connecting to Hermes backend after ${deps.requestTimeoutMs}ms`))
    })
    req.end()
  })
}
