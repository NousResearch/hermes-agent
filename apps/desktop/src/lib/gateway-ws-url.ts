import { resolveGatewayWsUrl } from '@hermes/shared'

import type { HermesConnection } from '@/global'

export function resolveDesktopGatewayWsUrl(
  desktop: Window['hermesDesktop'],
  connection: HermesConnection,
  options?: { signal?: AbortSignal }
): Promise<string> {
  // Only a registry-scoped descriptor may use the *For bridge (see
  // HermesConnection.registryScoped); an absent bridge fails closed rather
  // than minting the peer's URL against the local pool.
  const { connectionId, profile, registryScoped } = connection

  if (!registryScoped || !connectionId) {
    if (!options?.signal) {
      return resolveGatewayWsUrl(desktop, connection)
    }

    const mint = desktop.getGatewayWsUrl

    return resolveGatewayWsUrl(
      { getGatewayWsUrl: mint ? nextProfile => mint(nextProfile, options) : undefined },
      connection
    )
  }

  const mint = desktop.getGatewayWsUrlFor

  return resolveGatewayWsUrl(
    {
      getGatewayWsUrl: mint
        ? () => (options?.signal ? mint({ connectionId, profile }, options) : mint({ connectionId, profile }))
        : undefined
    },
    connection
  )
}
