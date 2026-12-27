import type { GatewayGroupRoom } from './canonical-group-registry'
import { getPluginCtx } from './shared'

/** The last room list each machine gave, kept across restarts so a machine that is off still shows
 *  its group chats. Only what a row paints; the chat itself stays on its machine. */
const STORAGE_KEY = 'last-known-rooms-v1'
const MAX_PER_MACHINE = 100

let kept: Record<string, GatewayGroupRoom[]> | null = null

function all(): Record<string, GatewayGroupRoom[]> {
  if (!kept) {
    const stored: unknown = getPluginCtx()?.storage?.get?.(STORAGE_KEY, {})
    kept = stored && typeof stored === 'object' && !(stored instanceof Promise) ? { ...stored as Record<string, GatewayGroupRoom[]> } : {}
  }

  return kept
}

function save(next: Record<string, GatewayGroupRoom[]>) {
  if (JSON.stringify(next) === JSON.stringify(kept)) {return}
  kept = next
  getPluginCtx()?.storage?.set?.(STORAGE_KEY, next)
}

export const lastRooms = (connectionId: string): GatewayGroupRoom[] => {
  const rooms = all()[connectionId]

  return Array.isArray(rooms) ? rooms : []
}

export function rememberRooms(connectionId: string, rooms: GatewayGroupRoom[]) {
  save({ ...all(), [connectionId]: rooms.slice(0, MAX_PER_MACHINE) })
}

/** A machine removed from this Desktop takes its rooms with it. */
export function forgetRoomsExcept(connectionIds: string[]) {
  save(Object.fromEntries(Object.entries(all()).filter(([connectionId]) => connectionIds.includes(connectionId))))
}
