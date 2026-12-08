/**
 * The Welcome screen's "Hermes works in your browser too" nudge (HADESK-525): a cloud machine
 * connected in Desktop already serves the web app at its own address, so the nudge opens that
 * address in the person's own browser, where the machine's sign-in takes over.
 *
 * Only a cloud machine connected in Desktop counts: the live connection first, then Desktop's saved
 * connections (its primary, then the last one used, then any other). A machine only listed in Portal
 * is not one. Dismissing is this device's answer, so the key stays out of the shared preferences.
 */

import { isHermesCloudUrl } from '@hermes/shared'
import { computed } from 'nanostores'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection, HermesConnection } from '@/global'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $connection } from '@/store/session'

export const WEB_APP_NUDGE_DISMISSED_KEY = 'hermes.desktop.webAppNudge.dismissed.v1'

/** Set once the nudge's × is pressed; kept on this device only. */
export const $webAppNudgeDismissed = persistentAtom(WEB_APP_NUDGE_DISMISSED_KEY, false, Codecs.bool)

export function dismissWebAppNudge(): void {
  $webAppNudgeDismissed.set(true)
}

/** The web app's address for a machine's base URL, or null when it is not an http(s) URL. Drops the
 *  query, fragment and trailing slashes the way Electron normalizes a saved remote URL. */
export function webAppUrl(raw: null | string | undefined): null | string {
  const value = typeof raw === 'string' ? raw.trim() : ''

  if (!value) {
    return null
  }

  let parsed: URL

  try {
    parsed = new URL(value)
  } catch {
    return null
  }

  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || !parsed.hostname) {
    return null
  }

  parsed.hash = ''
  parsed.search = ''
  let pathname = parsed.pathname

  while (pathname.endsWith('/')) {
    pathname = pathname.slice(0, -1)
  }

  parsed.pathname = pathname

  let text = parsed.toString()

  while (text.endsWith('/')) {
    text = text.slice(0, -1)
  }

  return text
}

function activeCloudUrl(connection: HermesConnection | null): null | string {
  if (connection?.mode !== 'remote') {
    return null
  }

  if (connection.remoteKind !== 'cloud' && !isHermesCloudUrl(connection.baseUrl)) {
    return null
  }

  return webAppUrl(connection.baseUrl)
}

/** A saved cloud machine: a cloud entry, a remote one cloud sync adopted (it keeps `kind: 'remote'`),
 *  or a remote one saved by hand at a Hermes Cloud address. */
function isSavedCloudMachine(entry: DesktopRegistryConnection): boolean {
  return (
    entry.kind === 'cloud' ||
    Boolean(entry.cloudAccountId?.trim() && entry.cloudMachineId?.trim()) ||
    (entry.kind === 'remote' && isHermesCloudUrl(entry.url))
  )
}

function savedCloudUrl(registry: DesktopConnectionsRegistry | null): null | string {
  const clouds = (registry?.connections ?? []).filter(entry => isSavedCloudMachine(entry) && webAppUrl(entry.url))

  const preferred =
    clouds.find(entry => entry.id === registry?.primary) ??
    clouds.find(entry => entry.id === registry?.lastUsed) ??
    clouds[0]

  return preferred ? webAppUrl(preferred.url) : null
}

/** The connected cloud machine's web app address, or null when Desktop has none connected. */
export function cloudWebAppUrl(
  connection: HermesConnection | null,
  registry: DesktopConnectionsRegistry | null
): null | string {
  return activeCloudUrl(connection) ?? savedCloudUrl(registry)
}

export const $cloudWebAppUrl = computed([$connection, $connectionsRegistry], cloudWebAppUrl)
