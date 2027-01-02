// Relative, not `@hermes/shared`: esbuild bundles electron/ without tsconfig paths.
import { pluginSocketPathFor, pluginWsPath } from '../../shared/src/plugin-ws-path'

import type { mintLocalGatewayTicket } from './local-gateway'
import { type GatewayEndpoint, localGatewayDial } from './local-gateway'

/** What the renderer's `pluginSocket` asks for: its plugin namespace, the path under it, and the
 *  (connectionId, profile) route every other plugin call resolves through. */
export interface PluginWsUrlRequest {
  connectionId?: unknown
  path?: unknown
  pluginId?: unknown
  profile?: unknown
}

/** `hermes:plugin:ws-url`'s reply: a one-use URL, null to stay on polling (not a local gateway), or
 *  the one refusal main can name, which the renderer stops on. Any other failure rejects, and the
 *  renderer keeps its capped retry: it cannot tell a refusal from a gateway that is away. */
export type PluginWsUrlReply = null | string | { refused: 'permission' }

/** A grant mint refused for a permission reason: an unsafe control path or a group-writable home
 *  (this Desktop's own checks, or the runtime bridge's `unsafe_control_permissions`). Unlike an
 *  owner that is restarting, draining or being re-ensured, it does not clear by itself. */
export function isMintPermissionRefusal(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return (
    message.startsWith('Unsafe gateway control path') ||
    message.startsWith('Profile home is writable by a group') ||
    (error as { reason?: unknown })?.reason === 'unsafe_control_permissions'
  )
}

interface ResolvedBackend {
  baseUrl: string
  gatewayEndpoint?: GatewayEndpoint
}

/** A fresh one-use plugin socket URL for a local gateway, null for any other backend (those keep
 *  the renderer's token path). The grant is the `native-http` one the plugin's REST calls already
 *  carry, minted for the routed profile and attached by `prepare` to that one dial as a header.
 *  The route resolves exactly as `hermes:gateway:ws-url(-for)` does: registry-scoped when the
 *  renderer names a connection, else the profile-keyed local pool. */
export function createPluginWsUrlHandler(deps: {
  ensureBackend: (profile: unknown) => Promise<ResolvedBackend>
  ensureRegistryBackend: (connectionId: unknown, profile: unknown) => Promise<ResolvedBackend>
  forgetLocalGatewayDescriptor: (profile: unknown, request: undefined, failed: unknown) => Promise<void> | void
  forgetRegistryLocalGatewayDescriptor: (
    connectionId: unknown,
    profile: unknown,
    failed?: unknown
  ) => Promise<void> | void
  launchHome: string
  mint?: typeof mintLocalGatewayTicket
  prepare: (origin: string, path: string, ticket: string, webContentsId: number) => string
}) {
  return async (request: PluginWsUrlRequest, webContentsId: number): Promise<PluginWsUrlReply> => {
    const { connectionId, profile } = request
    const path = pluginSocketPathFor(pluginWsPath(request?.pluginId, request?.path), profile)
    const ensure = () =>
      connectionId ? deps.ensureRegistryBackend(connectionId, profile) : deps.ensureBackend(profile)

    if (!(await ensure()).gatewayEndpoint) {
      return null
    }

    try {
      return await localGatewayDial({
        ensure,
        forget: failed =>
          connectionId
            ? deps.forgetRegistryLocalGatewayDescriptor(connectionId, profile, failed)
            : deps.forgetLocalGatewayDescriptor(profile, undefined, failed),
        launchHome: deps.launchHome,
        mint: deps.mint,
        prepare: (baseUrl, ticket) => deps.prepare(baseUrl, path, ticket, webContentsId),
        profile: typeof profile === 'string' ? profile : '',
        purpose: 'native-http'
      })
    } catch (error) {
      if (isMintPermissionRefusal(error)) {
        return { refused: 'permission' }
      }
      throw error
    }
  }
}
