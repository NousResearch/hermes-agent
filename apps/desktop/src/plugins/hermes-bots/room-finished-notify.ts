/**
 * The OS notification for a gateway group room whose run ended while the user was away.
 *
 * An open room view publishes its live state (`publishCanonicalRoomLive`); a working → not working
 * transition there is the room's run ending: settled, failed, or parked on the user. That goes out
 * through the plugin OS door, which the shell shows only while the user is away from Hermes and
 * which requests attention on the window (a taskbar flash; a Dock bounce on macOS), the same
 * attention a finished 1:1 chat gets. Only an open view publishes, and it only reads the room
 * while shown, so focusing the window is enough to land on the room: the toast navigates nowhere.
 */

import { fill } from './group-room-ui'
import { botsText } from './i18n'
import { getPluginCtx } from './shared'

export interface RoomFinishedOutcome { failed: boolean; needsYou: boolean }

/** Two views of one room publish the same transition a poll apart: one toast per run is enough. */
const REPEAT_MS = 10_000

const lastNotifiedAt = new Map<string, number>()

export function notifyRoomFinished(key: string, roomName: string | undefined, outcome: RoomFinishedOutcome, now = Date.now()): void {
  for (const [room, at] of lastNotifiedAt) {
    if (now - at >= REPEAT_MS) {lastNotifiedAt.delete(room)}
  }

  const ctx = getPluginCtx()

  if (!ctx || lastNotifiedAt.has(key)) {return}

  lastNotifiedAt.set(key, now)
  const labels = botsText().canonical
  const name = roomName?.trim()

  ctx.os.notify({
    title: name ? fill(labels.roomFinished, { group: name }) : labels.roomFinishedUnnamed,
    body: outcome.needsYou ? labels.rowNeedsYou : outcome.failed ? labels.rowFailed : labels.cycleSettled
  })
}

export function __resetRoomFinishedNotifyForTests(): void {
  lastNotifiedAt.clear()
}
