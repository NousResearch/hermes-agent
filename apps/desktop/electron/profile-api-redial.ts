import { type ProfileRouteOptions, resolveProfileBackendRoute } from './connection-config'
import { isStaleLocalGatewayError } from './local-gateway'

export interface ProfileApiFetchOptions {
  body?: unknown
  method?: string
  timeoutMs: number
  upload?: unknown
}

export interface ProfileApiRouteRequest {
  method?: string
  path?: string
}

export interface ProfileEnsureOptions {
  passive?: boolean
  request: ProfileApiRouteRequest
}

/**
 * Invalidate the cached canonical local-gateway descriptor for the backend
 * resolved by `(key, request)`. Unscopable mutating calls live in the profile
 * pool rather than on the shared primary backend (B2-15).
 */
export async function invalidateLocalGatewayRoute(deps: {
  clearPool: (key: string) => Promise<void> | void
  clearPrimary: () => Promise<void> | void
  key: string
  request?: ProfileApiRouteRequest
  routeOptions: (key: string, request?: ProfileApiRouteRequest) => ProfileRouteOptions
}): Promise<'pool' | 'primary'> {
  const route = resolveProfileBackendRoute(deps.key, deps.routeOptions(deps.key, deps.request))

  if (route.backend === 'primary') {
    await deps.clearPrimary()

    return 'primary'
  }

  await deps.clearPool(deps.key)

  return 'pool'
}

/**
 * Send a v1 profile REST request, forgetting and re-ensuring the same routed
 * backend once when a cached canonical local gateway descriptor fails with a
 * stale-ticket error (B2-15). Preserves the original request's routing inputs
 * (`method`, `rawPath`, `passive`) and payload (`body`, `upload`, `timeoutMs`).
 */
export async function sendProfileApiRequest<
  TDescriptor extends { gatewayEndpoint?: unknown },
  TResponse,
  TProfile extends string | null | undefined = string
>(deps: {
  body?: unknown
  ensure: (profile: TProfile, opts: ProfileEnsureOptions) => Promise<TDescriptor>
  fetch: (connection: TDescriptor, requestPath: string, opts: ProfileApiFetchOptions) => Promise<TResponse>
  forget: (profile: TProfile, request: ProfileApiRouteRequest, failed: TDescriptor) => Promise<void> | void
  method?: string
  passive?: boolean
  rawPath?: string
  requestPath: string
  routeProfile: TProfile
  timeoutMs: number
  upload?: unknown
}): Promise<{ connection: TDescriptor; response: TResponse }> {
  const routeRequest: ProfileApiRouteRequest = { method: deps.method, path: deps.rawPath }
  const ensureOpts: ProfileEnsureOptions = { passive: deps.passive, request: routeRequest }

  const fetchOpts: ProfileApiFetchOptions = {
    body: deps.body,
    method: deps.method,
    timeoutMs: deps.timeoutMs,
    upload: deps.upload
  }

  const first = await deps.ensure(deps.routeProfile, ensureOpts)

  if (!first.gatewayEndpoint) {
    return { connection: first, response: await deps.fetch(first, deps.requestPath, fetchOpts) }
  }

  try {
    return { connection: first, response: await deps.fetch(first, deps.requestPath, fetchOpts) }
  } catch (error) {
    if (!isStaleLocalGatewayError(error)) {
      throw error
    }

    await deps.forget(deps.routeProfile, routeRequest, first)

    const next = await deps.ensure(deps.routeProfile, ensureOpts)

    return { connection: next, response: await deps.fetch(next, deps.requestPath, fetchOpts) }
  }
}
