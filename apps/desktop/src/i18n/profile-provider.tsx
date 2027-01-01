import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useRef } from 'react'

import { $gateway } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { syncBackendLocalePacks } from './backend-packs'
import { I18nProvider } from './context'
import { resetLazyCatalogs, unregisterAppLocaleSource } from './registry'
import { $requestedLocale } from './runtime'

/** Keep gateway/store imports outside the shared i18n context's import graph. */
export function ProfileI18nProvider({ children }: { children: ReactNode }) {
  const profile = useStore($activeGatewayProfile)
  const connection = useStore($connection)

  // The API captures the real read origin (including legacy profile overrides).
  // This is an invalidation key, not an explicit local/registry request pin.
  const scopeKey = JSON.stringify([
    connection?.connectionId ?? null,
    connection?.registryScoped ?? false,
    connection?.baseUrl,
    connection?.profile,
    profile
  ])

  useBackendLocalePacks(scopeKey)

  return <I18nProvider scopeKey={scopeKey}>{children}</I18nProvider>
}

/**
 * Mirror the active backend's language packs into the app-locale registry:
 * `i18n.languages` for the switcher, `i18n.catalog {surface:'desktop'}` for the
 * language `display.language` asks for. Re-syncs when the socket comes up or
 * its client is published (boot reports `open` before `$gateway` is set, so
 * the client is a dependency, not a one-off read), when the requested
 * language changes, and on a profile/connection switch.
 *
 * A switch keeps the previous layer until the new scope's backend answers:
 * the swap is atomic and a no-op when the packs match (all agents of one host
 * do), so the switch re-renders nothing. A scope whose backend cannot answer
 * drops the previous layer — a soft re-home must not leak one profile's
 * strings into the next.
 */
function useBackendLocalePacks(scopeKey: string): void {
  const gateway = useStore($gateway)
  const gatewayState = useStore($gatewayState)
  const requested = useStore($requestedLocale)
  const open = gatewayState === 'open'

  // The Webapp's language chunks come from this server: one that failed while it was away is asked
  // for again when it answers.
  useEffect(() => {
    if (open) {
      resetLazyCatalogs()
    }
  }, [open])

  // The scope the registry's backend layer came from.
  const layerScope = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- records which scope's pack the registry holds, not an atom mirror
  useEffect(() => {
    const dropForeignLayer = () => {
      if (layerScope.current !== scopeKey) {
        unregisterAppLocaleSource('backend')
        layerScope.current = scopeKey
      }
    }

    if (!open || !gateway) {
      dropForeignLayer()

      return
    }

    let current = true

    void syncBackendLocalePacks(
      (method, params) => gateway.request(method, params),
      requested,
      () => current
    ).then(applied => {
      if (!current) {
        return
      }

      if (applied) {
        layerScope.current = scopeKey
      } else {
        dropForeignLayer()
      }
    })

    return () => {
      current = false
    }
  }, [gateway, open, requested, scopeKey])
}
