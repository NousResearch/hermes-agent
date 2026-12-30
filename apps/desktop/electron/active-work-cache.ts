// Fallback copy of every window's in-flight turns for the quit guard.
//
// Renderers publish `hermes:active-work`; main keys the live reports by
// webContents id. That map is dropped the moment a webContents is destroyed
// (a stream can reload mid-turn), so the quit guard also merges a cache that
// survives the loss. The cache must aggregate across windows: a fresh idle
// window publishing `{ count: 0, titles: [] }` says nothing about the turns a
// different window is running, and must not erase them (#177494).
//
// A window that goes away keeps its last report for a short grace window so a
// reload/crash mid-turn still confirms the quit; once the grace passes, or
// every tracked window reports idle, the cache is empty again.
//
// Pure and Electron-free (the clock is injected) so it can be unit-tested,
// mirroring stream-throttle.ts.

import { type ActiveWork, mergeActiveWork, NO_ACTIVE_WORK, turnsOnly } from './quit-guard'

/** How long a vanished window's last turn keeps guarding the quit. Covers a
 * renderer reload/crash plus the time it takes the user to reach the quit. */
export const ACTIVE_WORK_GRACE_MS = 60_000

interface WindowReport {
  /** Turns only: a window's unsaved files die with its webContents. */
  work: ActiveWork
  /** Set once the webContents is gone; a live window never expires. */
  goneAt?: number
}

export interface ActiveWorkCache {
  /** Every publish, idle or not; replaces that window's previous report. */
  record(id: number, work: ActiveWork): void
  /** The window's webContents is gone: keep its last turn for the grace window. */
  forget(id: number): void
  /** Merged turns still worth guarding a quit for. */
  current(): ActiveWork
}

export function createActiveWorkCache(options: { now?: () => number; graceMs?: number } = {}): ActiveWorkCache {
  const now = options.now ?? Date.now
  const graceMs = options.graceMs ?? ACTIVE_WORK_GRACE_MS
  const reports = new Map<number, WindowReport>()
  // Renderer whose report arrived last. That turn is the freshest evidence we
  // have, so no other window's silence may expire it; only a report superseded
  // by a later publish gives way to the grace timer.
  let lastPublisher: number | undefined

  return {
    record(id, work) {
      reports.set(id, { work: turnsOnly(work) })
      lastPublisher = id
    },

    forget(id) {
      const report = reports.get(id)

      if (!report) {
        return
      }

      // Nothing in flight: no turn to protect, and no reason to remember it.
      if (report.work.count === 0) {
        reports.delete(id)

        return
      }

      report.goneAt = now()
    },

    current() {
      const nowMs = now()

      for (const [id, report] of reports) {
        const superseded = id !== lastPublisher

        if (superseded && report.goneAt !== undefined && nowMs - report.goneAt >= graceMs) {
          reports.delete(id)
        }
      }

      if (reports.size === 0) {
        return NO_ACTIVE_WORK
      }

      return mergeActiveWork([...reports.values()].map(report => report.work))
    }
  }
}
