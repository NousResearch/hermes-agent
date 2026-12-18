import { useStore } from '@nanostores/react'
import { type ReactNode, useCallback, useEffect, useRef } from 'react'

import { $gateway } from '@/store/gateway'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import {
  $backendTooOldLocale,
  type BackendLocaleRequest,
  dropBackendLocalePacks,
  ensureBackendLocalePack,
  syncBackendLocalePacks
} from './backend-packs'
import { I18nProvider, useI18n } from './context'
import { localeMeta } from './languages'
import { $requestedLocale } from './runtime'
import type { Locale } from './types'

/** Cold plugin discovery (the first `i18n.*` read after a start or an install)
 *  can outlast the default 30s request deadline. */
const DISCOVERY_TIMEOUT_MS = 120_000

/** A cold catalog clone plus plugin activation, before discovery. */
const INSTALL_TIMEOUT_MS = 600_000

type GatewayClient = NonNullable<ReturnType<typeof $gateway.get>>

/** The window's config owner. The API captures the real read origin
 *  (including legacy profile overrides); this is an invalidation key, not an
 *  explicit local/registry request pin. */
function localeScopeKey(connection: ReturnType<typeof $connection.get>, profile: string): string {
  return JSON.stringify([
    connection?.connectionId ?? null,
    connection?.registryScoped ?? false,
    connection?.baseUrl,
    connection?.profile,
    profile
  ])
}

const currentLocaleScopeKey = () => localeScopeKey($connection.get(), $activeGatewayProfile.get())

/** `i18n.*` read and install the packs of `profile`'s home, not the launch
 *  profile's: a multiplexing gateway serves several homes from one socket. */
function profileScopedRequest(
  gateway: GatewayClient,
  profile: string,
  timeoutFor: (method: string) => number
): BackendLocaleRequest {
  const name = profile.trim()

  return (method, params) => gateway.request(method, name ? { ...params, profile: name } : params, timeoutFor(method))
}

/** Keep gateway/store imports outside the shared i18n context's import graph. */
export function ProfileI18nProvider({ children }: { children: ReactNode }) {
  const profile = useStore($activeGatewayProfile)
  const connection = useStore($connection)
  const scopeKey = localeScopeKey(connection, profile)

  useBackendLocalePacks(scopeKey, profile)

  const ensureLocale = useCallback(async (locale: Locale) => {
    // An install that outlives its scope must not apply its pack layer to the next one.
    const started = currentLocaleScopeKey()

    const timeoutFor = (method: string) => (method === 'i18n.install' ? INSTALL_TIMEOUT_MS : DISCOVERY_TIMEOUT_MS)

    // Resolved per call: a language no backend pack provides (a plugin's)
    // switches without a connection; only a pack install or load needs one.
    const request: BackendLocaleRequest = (method, params) => {
      const gateway = $gateway.get()

      if (!gateway || $gatewayState.get() !== 'open') {
        return Promise.reject(new Error('Hermes is not connected, so the language pack cannot be installed'))
      }

      return profileScopedRequest(gateway, $activeGatewayProfile.get(), timeoutFor)(method, params)
    }

    await ensureBackendLocalePack(request, locale, () => currentLocaleScopeKey() === started)
  }, [])

  return (
    <I18nProvider ensureLocale={ensureLocale} scopeKey={scopeKey}>
      <BackendTooOldLanguageNotice scopeKey={scopeKey} />
      {children}
    </I18nProvider>
  )
}

const TOO_OLD_NOTICE_ID = 'language-backend-too-old'

/** A saved language the connected Hermes is too old to deliver renders English: say so once per
 *  scope and language, passively (no focus or navigation), instead of switching language silently.
 *  The language row in Settings keeps saying it while it holds. */
function BackendTooOldLanguageNotice({ scopeKey }: { scopeKey: string }) {
  const { t } = useI18n()
  const tooOld = useStore($backendTooOldLocale)
  const shown = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- records which notice was shown, not an atom mirror
  useEffect(() => {
    const key = tooOld ? JSON.stringify([scopeKey, tooOld]) : null

    if (!tooOld || shown.current === key) {
      return
    }

    shown.current = key
    notify({ id: TOO_OLD_NOTICE_ID, kind: 'warning', message: t.language.backendTooOld(localeMeta(tooOld).endonym) })
  }, [scopeKey, t, tooOld])

  return null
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
 * drops the previous layer and its install offers — a soft re-home must not
 * leak one profile's strings (or packs to install) into the next.
 */
function useBackendLocalePacks(scopeKey: string, profile: string): void {
  const gateway = useStore($gateway)
  const gatewayState = useStore($gatewayState)
  const requested = useStore($requestedLocale)
  const open = gatewayState === 'open'
  // The scope the registry's backend layer came from.
  const layerScope = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- records which scope's pack the registry holds, not an atom mirror
  useEffect(() => {
    const dropForeignLayer = () => {
      if (layerScope.current !== scopeKey) {
        dropBackendLocalePacks()
        layerScope.current = scopeKey
      }
    }

    if (!open || !gateway) {
      dropForeignLayer()

      return
    }

    let current = true

    // A background read: it never blocks the English first paint.
    void syncBackendLocalePacks(
      profileScopedRequest(gateway, profile, method => (method === 'i18n.restore' ? INSTALL_TIMEOUT_MS : DISCOVERY_TIMEOUT_MS)),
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
  }, [gateway, open, profile, requested, scopeKey])
}
