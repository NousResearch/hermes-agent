import { resolveGatewayWsUrl } from '@hermes/shared'

import type { HermesConnection } from '@/global'

export function resolveDesktopGatewayWsUrl(
  desktop: Window['hermesDesktop'],
  connection: HermesConnection,
  /** `wake`: the user's own reconnect, whose fresh ticket may re-ask a refused Cloud sign-in (main
   *  parks every other mint behind the Sign in again prompt). */
  options?: { signal?: AbortSignal; wake?: boolean }
): Promise<string> {
  // Only a registry-scoped descriptor may use the *For bridge (see
  // HermesConnection.registryScoped); an absent bridge fails closed rather
  // than minting the peer's URL against the local pool.
  const { connectionId, profile, registryScoped } = connection

  if (!registryScoped || !connectionId) {
    if (!options?.signal && !options?.wake) {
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
        ? () => {
            const payload = { connectionId, profile, ...(options?.wake && { wake: true }) }

            return options?.signal ? mint(payload, options) : mint(payload)
          }
        : undefined
    },
    connection
  )
}
