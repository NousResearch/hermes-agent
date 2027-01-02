import { ipcMain, type Session } from 'electron'

const FLUSH_INTERVAL_MS = 1_000

const scheduled = new WeakSet<Session>()

/**
 * Chromium holds localStorage writes in memory for seconds, longer while writes are frequent, and
 * only a clean quit commits what is left: a crash or a force-quit lost the unsent text typed since.
 * A window reports each write it cannot afford to lose; its session is flushed within a second of
 * the first report, which covers every write made before the flush, and a later report schedules
 * the next one.
 */
export function registerStorageFlush() {
  ipcMain.on('hermes:storage:flush', event => {
    const { session } = event.sender

    if (scheduled.has(session)) {
      return
    }

    scheduled.add(session)
    setTimeout(() => {
      scheduled.delete(session)
      session.flushStorageData()
    }, FLUSH_INTERVAL_MS)
  })
}
