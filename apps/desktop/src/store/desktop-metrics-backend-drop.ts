import type { BackendDisconnectDetail } from './desktop-metrics'

const DROP_SETTLE_MS = 3000
// How long a drop waits for the redial's `gateway.ready` before it is recorded unattributed.
const DROP_REDIAL_READY_CAP_MS = 60_000

interface PendingDrop {
  at: number
  detail: BackendDisconnectDetail
  epoch: null | string
  ready: boolean
  timer: ReturnType<typeof setTimeout>
}

/** Classifies primary-socket drops for `backend_disconnect` friction. *enabled* and *record* are
 *  the metrics module's consent check and friction sink (injected: no import cycle). */
export function createBackendDropRecorder({
  enabled,
  record
}: {
  enabled: () => boolean
  record: (detail: BackendDisconnectDetail) => void
}) {
  let pendingDrop: null | PendingDrop = null
  let lastBackendExitAt = 0

  const discard = () => {
    if (pendingDrop) {
      clearTimeout(pendingDrop.timer)
      pendingDrop = null
    }
  }

  const settle = () => {
    const settled = pendingDrop

    discard()

    if (settled) {
      record(settled.detail)
    }
  }

  return {
    /** The primary gateway socket dropped after a healthy boot. *epoch* is the
     *  `replay_epoch` of the backend it was attached to. Recorded once, when the
     *  redial's `gateway.ready` names the backend (`noteReady`, never before
     *  the settle window) or after DROP_REDIAL_READY_CAP_MS without one. A redial
     *  storm keeps this one record. A gateway switch starting in the settle window
     *  (Restart Hermes recycles the backend before the switch flag rises) cancels it. */
    noteDrop(reason: 'timeout' | null, epoch: null | string = null, now = Date.now()): void {
      if (pendingDrop || !enabled()) {
        return
      }

      pendingDrop = {
        at: now,
        detail: now - lastBackendExitAt < DROP_SETTLE_MS ? 'backend_exit' : (reason ?? 'network'),
        epoch,
        ready: false,
        timer: setTimeout(settle, DROP_REDIAL_READY_CAP_MS)
      }
    },

    /** The primary redial got `gateway.ready`. A different `replay_epoch` is a new
     *  backend process: the drop was the old one going away (restart or exit). */
    noteReady(epoch: null | string, now = Date.now()): void {
      const drop = pendingDrop

      if (!drop || drop.ready) {
        return
      }

      drop.ready = true

      if (epoch !== null && drop.epoch !== null && epoch !== drop.epoch) {
        drop.detail = 'backend_exit'
      }

      clearTimeout(drop.timer)
      drop.timer = setTimeout(settle, Math.max(0, drop.at + DROP_SETTLE_MS - now))
    },

    /** Main reported the local backend process exited (not during a switch). */
    noteExited(now = Date.now()): void {
      lastBackendExitAt = now

      if (pendingDrop) {
        pendingDrop.detail = 'backend_exit'
      }
    },

    /** A deliberate gateway switch began: a drop still in its settle window was part
     *  of it; an older one is recorded as it stands. */
    cancel(now = Date.now()): void {
      if (pendingDrop && now - pendingDrop.at < DROP_SETTLE_MS) {
        discard()
      } else {
        settle()
      }
    },

    /** Forget a pending drop without recording it (consent withdrawn). */
    discard,

    /** Forget everything, including the last backend exit (tests). */
    reset(): void {
      discard()
      lastBackendExitAt = 0
    }
  }
}
