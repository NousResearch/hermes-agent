import { isStaleLocalGatewayError } from './local-gateway'
import { checkTransferDestination, checkTransferSource } from './transfer-destination'

/** One registry REST send: the descriptor that answered, the path scoped to it, and the reply. */
export interface RegistryApiSend<TDescriptor, TResponse> {
  connection: TDescriptor
  requestPath: string
  response: TResponse
}

/**
 * Send a registry-pinned REST request. A local gateway descriptor (`gatewayEndpoint`) pins the owner
 * that answered the first ensure; once a gateway restart retires it, every ticket mint fails before the
 * request is sent. Forget it and re-ensure once, as the v1 route and the registry WS dial do. A second
 * failure is a real error. A remote descriptor mints no local ticket, so it is sent exactly once, and a
 * request the server may have received is never retried.
 */
export async function sendRegistryApiRequest<
  TDescriptor extends { baseUrl?: string; gatewayEndpoint?: unknown },
  TResponse
>(deps: {
  ensure: () => Promise<TDescriptor>
  expectedTransferSource?: string
  expectedTransferUrl?: string
  fetch: (connection: TDescriptor, requestPath: string) => Promise<TResponse>
  /** Retires `failed`, the descriptor whose owner is gone, and nothing else. */
  forget: (failed: TDescriptor) => Promise<void> | void
  pathFor: (connection: TDescriptor) => string
  /** The saved row the ensure dialed; only read for an SSH source pin. */
  savedRow?: () => Parameters<typeof checkTransferSource>[1]
}): Promise<RegistryApiSend<TDescriptor, TResponse>> {
  const send = async (connection: TDescriptor): Promise<RegistryApiSend<TDescriptor, TResponse>> => {
    const requestPath = deps.pathFor(connection)

    // The registry ID can be redialed at a different address after the renderer checked it.
    checkTransferDestination(deps.expectedTransferUrl, connection.baseUrl)
    // An SSH descriptor's base URL is a local tunnel, so check the saved row it was dialed from.
    if (deps.expectedTransferSource !== undefined) {
      checkTransferSource(deps.expectedTransferSource, deps.savedRow?.())
    }

    return { connection, requestPath, response: await deps.fetch(connection, requestPath) }
  }

  const first = await deps.ensure()

  try {
    return await send(first)
  } catch (error) {
    if (!first.gatewayEndpoint || !isStaleLocalGatewayError(error)) {
      throw error
    }

    await deps.forget(first)

    return send(await deps.ensure())
  }
}
