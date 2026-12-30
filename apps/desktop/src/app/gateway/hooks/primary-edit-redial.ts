import type { HermesConnection } from '@/global'
import { $gateway } from '@/store/gateway'
import { $runtimeStatus, runtimeSessionOwner } from '@/store/session-states'

interface PrimaryEditRedialOptions {
  /** The window shows its own socket's route and nothing else is moving it. */
  canRedial: () => boolean
  connection: () => HermesConnection | null
  redial: (options: { forceRevalidate: boolean }) => void
}

/**
 * The address of the machine this window's own socket serves was edited: redial it once its work is done.
 * Only for a machine reached by URL. Every window shares one SSH tunnel per machine, so a later window's
 * redial would close the tunnel an earlier one had just opened.
 */
export function createPrimaryEditRedial({ canRedial, connection, redial }: PrimaryEditRedialOptions) {
  let edited: null | string = null

  const serving = (connectionId: null | string) => {
    const current = connection()

    return current && current.connectionId === connectionId && current.remoteKind !== 'ssh' ? current : null
  }

  // Only a proven different connection can safely be ignored, even across shared profiles.
  const working = () =>
    Object.entries($runtimeStatus.get()).some(([id, status]) => {
      const owner = runtimeSessionOwner(id)

      return (
        (status.busy || status.needsInput) && (!owner || typeof owner === 'string' || owner.connectionId === edited)
      )
    })

  const drain = () => {
    const current = edited ? serving(edited) : null

    if (!current || !canRedial() || working()) {
      return
    }

    edited = null
    // A healthy old URL passes the normal probe. Only the startup route needs its cached
    // descriptor dropped: main already retired the pool for explicit getConnectionFor routes.
    redial({ forceRevalidate: !current.registryScoped })
  }

  // Work that ended, or this window going back to its own socket: the edit applies before that socket is used again.
  const stops = [$runtimeStatus.listen(drain), $gateway.listen(drain)]

  return {
    dispose: () => stops.forEach(stop => stop()),
    drain,
    edited(connectionId: string): void {
      const current = serving(connectionId)

      if (current?.registryScoped || current?.source === 'registry') {
        edited = connectionId
        drain()
      }
    },
    removed(connectionId: string): void {
      if (edited === connectionId) {
        edited = null
      }
    }
  }
}
