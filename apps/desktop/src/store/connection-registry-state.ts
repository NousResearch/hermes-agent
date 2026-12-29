import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import type { DesktopConnectionKind, DesktopConnectionsRegistry } from '@/global'
import { hostHas } from '@/lib/host-capabilities'

/** Null only for the legacy profile-only Desktop topology. Once Electron has
 * published a registry, profile names are source-local and are not owners. */
export const $connectionsRegistry = atom<DesktopConnectionsRegistry | null>(null)

export function registryConnectionKind(connectionId: string): DesktopConnectionKind | undefined {
  return $connectionsRegistry.get()?.connections.find(entry => entry.id === connectionId)?.kind
}

/**
 * The registry source a pick of a NAMED profile dials while `connectionId` is
 * the active source. On This device that is the legacy profile-only door (null),
 * where the main process resolves the profile's own remote override (#94166).
 * With a remote primary that door ends at the primary for every profile without
 * an override, so This device is named explicitly: its registry route still
 * resolves the override first, then stays on this machine (#156095). A Webapp
 * tab's legacy door is its serving origin, whatever the shared list's primary.
 */
export function namedPickConnectionId(connectionId: null | string): null | string {
  if (connectionId !== LOCAL_CONNECTION_ID) {
    return connectionId
  }

  const primary = $connectionsRegistry.get()?.primary
  const remotePrimary = Boolean(primary) && primary !== LOCAL_CONNECTION_ID

  return remotePrimary && !hostHas('servingOriginConnection') ? LOCAL_CONNECTION_ID : null
}

/**
 * The backend profile the managed SSH connection *connectionId* serves every Desktop agent as: its
 * `remoteProfile`, which managedSshConfig() dials (null when it pins none, or is not SSH). Undefined
 * until the registry is loaded: the backend identity is not known yet.
 */
export function sshRemoteProfile(
  connectionId: string,
  registry: DesktopConnectionsRegistry | null = $connectionsRegistry.get()
): null | string | undefined {
  const row = registry?.connections.find(entry => entry.id === connectionId)

  return registry ? (row?.kind === 'ssh' && row.remoteProfile) || null : undefined
}

export function hasRegistryTopology(): boolean {
  // The bridge exists before its asynchronous cache load. Treat that window
  // (and a failed list IPC) as registry topology so owner routing fails closed;
  // only an older Desktop without the registry capability is truly legacy.
  // Node-side callers (main-process helpers, node-environment tests) have no
  // `window`: a loaded registry still counts, the bridge simply cannot.
  return (
    $connectionsRegistry.get() !== null ||
    (typeof window !== 'undefined' && Boolean(window.hermesDesktop?.connections?.list))
  )
}
