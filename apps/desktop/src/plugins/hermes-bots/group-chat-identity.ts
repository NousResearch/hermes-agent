/**
 * Which classic group chat is which. A room's id is its identity and its name
 * is only shown: two rooms with different ids stay two, however equal their
 * names are. A room without an id (made by a Desktop older than v2026.8.19) is
 * one with an id only when they share a message; two without an id share their
 * key in the mirror, so they are one by name.
 *
 * The store is keyed by a name unique on this Desktop. When the name of an
 * arriving room is taken it is stored as "Budget 2" and keeps its real name in
 * `sharedName`, which is what the mirror and the bots' `groups[]` carry.
 */

import { groupChatSyncEntryKey, uniqueGroupChatName } from './group-chat'
import type { GroupChat, GroupMessage } from './types'

type Rooms = Record<string, GroupChat>

const isKey = (label: string) => label.startsWith('id:') || label.startsWith('name:')

export function sharedGroupName(name: string, room: GroupChat | undefined) {
  return room?.sharedName || name
}

/** Name here of the room without an id that a mirror keeps under `name`. */
export function groupWithoutId(name: string, rooms: Rooms) {
  return Object.keys(rooms).find(other => !rooms[other].roomId && sharedGroupName(other, rooms[other]) === name)
}

/** Proof beyond the name that two copies are one room. */
function shareMessage(left: GroupMessage[] = [], right: GroupMessage[] = []) {
  const keys = new Set(left.map(groupChatSyncEntryKey))

  return right.some(entry => keys.has(groupChatSyncEntryKey(entry)))
}

/** A record that only keeps a place in the list (section, order, pin) for a name. */
const isPlaceholder = (room: GroupChat) => !room.roomId && !room.tombstone && !room.log?.length && !room.members?.length

/** Name here of an arriving room, if it is here. */
export function localGroupName(
  roomId: null | string,
  name: string,
  log: GroupMessage[],
  byId: Map<string, string>,
  rooms: Rooms
) {
  const known = roomId ? byId.get(roomId) : groupWithoutId(name, rooms)

  return (
    known ??
    Object.keys(rooms).find(
      other =>
        !(roomId && rooms[other].roomId) &&
        sharedGroupName(other, rooms[other]) === name &&
        (isPlaceholder(rooms[other]) || shareMessage(rooms[other].log, log))
    )
  )
}

/** Where an arriving room is stored, and its real name when that differs. `newName`: its name was changed elsewhere, or it is new here. */
export function placeGroupChat(localName: string | undefined, displayName: string, newName: boolean, rooms: Rooms) {
  const current = localName ? sharedGroupName(localName, rooms[localName]) : null
  const shared = current === null || newName ? displayName : current

  const name =
    localName && shared === current
      ? localName
      : uniqueGroupChatName(
          shared,
          new Set(Object.keys(rooms).filter(other => other !== localName && !rooms[other].tombstone))
        )

  return { name, sharedName: name === shared ? undefined : shared }
}

/** A copy without an id that older Desktops left under a name a room gives up; `log` is that room's, the proof that a copy is its own. */
export interface OldCopy {
  log: GroupMessage[]
  name: string
}

/** Rooms a sync job names: by key (`id:…`, `name:…`), by a bare name, which only ever means a room without an id, or as an old copy. */
export function namedInJob(labels: Iterable<OldCopy | string>) {
  const named = [...labels]

  return (name: string, roomId?: null | string, log?: GroupMessage[]) =>
    named.some(label =>
      typeof label === 'string'
        ? (roomId ? [`id:${roomId}`] : [name, `name:${name}`]).includes(label)
        : !roomId && label.name === name && shareMessage(label.log, log)
    )
}

/** What the mirror loses when the room gives up its name, beside the room itself. */
export function oldCopyOf(name: string, room: GroupChat | undefined): OldCopy | string {
  const shared = sharedGroupName(name, room)

  return room?.roomId ? { log: room.log || [], name: shared } : `name:${shared}`
}

/** Mirror keys a job retires: the rooms it names by key, and an old copy only on its own proof. */
export function retiredGroupKeys(
  labels: (OldCopy | string)[] = [],
  mirrored: Record<string, { log?: GroupMessage[] }> = {}
) {
  return labels
    .filter(label =>
      typeof label === 'string' ? isKey(label) : shareMessage(label.log, mirrored[`name:${label.name}`]?.log)
    )
    .map(label => (typeof label === 'string' ? label : `name:${label.name}`))
}

/** Live rooms here with this real name, `except` one. More than one: a name in `groups[]` can mean any of them. */
export function roomsNamed(shared: string, rooms: Rooms, except?: string) {
  return Object.keys(rooms).filter(
    name =>
      name !== except &&
      !rooms[name].tombstone &&
      !isPlaceholder(rooms[name]) &&
      sharedGroupName(name, rooms[name]) === shared
  )
}

/** A bot's `groups[]` after a rename. `keep`: another room of the old name seats it too. */
export const renamedInGroups = (groups: string[], old: string, next: string, keep: boolean) => [
  ...new Set(groups.flatMap(name => (name !== old ? [name] : keep ? [name, next] : [next])))
]
