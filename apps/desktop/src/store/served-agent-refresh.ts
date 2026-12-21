import { LOCAL_CONNECTION_ID } from '@hermes/shared'

/**
 * A Webapp tab routes this gateway's agents on its cached served set, which predates an agent the
 * gateway adopted a moment ago: a dial on that answer is refused with "does not serve agent". Every
 * door a user gesture opens on this tab's own gateway (picking an agent, opening its row, the first
 * send) reads the set again before it dials. A background caller (a roster poll, a metrics read)
 * keeps the cache. No-op for another source, for a profile the set already serves, and outside the
 * Webapp; bounded, and a failed read leaves the cached set standing.
 */
export async function refreshServedAgent(
  connectionId: null | string,
  profile: string,
  spawnPriority: 'background' | 'foreground' = 'foreground'
): Promise<void> {
  const connection = (connectionId ?? '').trim()

  if (spawnPriority === 'background' || (connection && connection !== LOCAL_CONNECTION_ID)) {
    return
  }

  await window.hermesDesktop?.refreshServedProfile?.(profile).catch(() => undefined)
}
