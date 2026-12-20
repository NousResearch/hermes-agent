/**
 * The OS notification for a gateway group room whose run ended while the user was away.
 *
 * An open room view publishes its live state (`publishCanonicalRoomLive`); a working → not working
 * transition there is the room's run ending: settled, failed, or parked on the user. That goes out
 * through the plugin OS door, which the shell shows only while the user is away from Hermes and
 * which flashes the taskbar entry / bounces the Dock icon until the window is focused again, the
 * same attention a finished 1:1 chat gets. Only an open view publishes, and it only reads the room
 * while shown, so focusing the window is enough to land on the room: the toast navigates nowhere.
 */

import { fill } from './group-room-ui'
import { botsText } from './i18n'
import { getPluginCtx } from './shared'

export interface RoomFinishedOutcome { failed: boolean; needsYou: boolean }

/** Two views of one room publish the same transition a poll apart: one toast per run is enough. */
export const ROOM_FINISHED_REPEAT_MS = 10_000

const lastNotifiedAt = new Map<string, number>()

export function notifyRoomFinished(key: string, roomName: string | undefined, outcome: RoomFinishedOutcome, now = Date.now()): void {
  for (const [room, at] of lastNotifiedAt) {
    if (now - at >= ROOM_FINISHED_REPEAT_MS) {lastNotifiedAt.delete(room)}
  }

  if (lastNotifiedAt.has(key)) {return}

  const notify = getPluginCtx()?.os?.notify

  if (typeof notify !== 'function') {return}

  lastNotifiedAt.set(key, now)
  const labels = botsText().canonical
  const name = roomName?.trim()

  try {
    notify({
      title: name ? fill(labels.roomFinished, { group: name }) : labels.roomFinishedUnnamed,
      body: outcome.needsYou ? labels.rowNeedsYou : outcome.failed ? labels.rowFailed : labels.cycleSettled
    })
  } catch {
    // A missing or broken shell must never break the room view that published the state.
  }
}

export function __resetRoomFinishedNotifyForTests(): void {
  lastNotifiedAt.clear()
}
