import * as sdk from '@hermes/plugin-sdk'
import { atom, host, useQuery, useValue } from '@hermes/plugin-sdk'
import { useEffect, useMemo } from 'react'

import type { CanonicalGroupMessages } from './canonical-group-locales'
import { disbandCanonicalGroup, discoverCanonicalGroups, listAllCanonicalRooms, listCanonicalRooms } from './canonical-groups'
import type { CanonicalGroupBinding, CanonicalGroupRoute, CanonicalRoom, CanonicalRoomMember } from './canonical-groups'
import { $groupChats, uniqueGroupChatName, updateGroupChat } from './group-chat'
import { liveGroupChatNames } from './group-membership'
import { closeGroupChatMainTab } from './group-panes'
import { rpcMethodMissing } from './rpc-errors'
import { ID } from './shared'

// One-shot sidebar intent, consumed only by the visible workspace for this exact route.
export const $roomMenuAction = atom<{ key: string; action: 'rename' | 'settings' } | null>(null)

export function requestRoomMenuAction(key: string, action: 'rename' | 'settings') {
  const request = { key, action }
  $roomMenuAction.set(request)
  // A failed navigation must not open an editor on a later visit.
  setTimeout(() => {
    if ($roomMenuAction.get() === request) {$roomMenuAction.set(null)}
  }, 10000)
}

export const $canonicalGroupBindings = atom<Record<string, CanonicalGroupBinding>>({})
// Bumped when this window creates or disbands a room, so the roster re-reads `groups.list` now.
const $canonicalGroupListRevision = atom(0)
// Rooms this window saw disbanded. A `groups.list` that started before the
// disband (or a failed re-read keeping the last good list) never lists them again.
export const $disbandedGatewayRooms = atom<ReadonlySet<string>>(new Set())

export function refreshGatewayGroupRooms(): void {
  $canonicalGroupListRevision.set($canonicalGroupListRevision.get() + 1)
}

/** Drop a disbanded room's key and every alias to it, then re-read the sidebar list. */
export function forgetCanonicalGroup({ connectionId, profile, roomId }: CanonicalGroupBinding): void {
  for (const [name, record] of Object.entries($groupChats.get())) {
    const owner = record.engine

    if (typeof owner !== 'object' || owner.connectionId !== connectionId || owner.profile !== profile || owner.roomId !== roomId) {continue}
    updateGroupChat(name, room => ({ ...room, tombstone: true }), { sync: false })
    const remaining = { ...$groupChats.get() }
    delete remaining[name]
    $groupChats.set(remaining)
  }

  $disbandedGatewayRooms.set(new Set($disbandedGatewayRooms.get()).add(canonicalGroupKey({ connectionId, profile }, roomId)))
  $canonicalGroupBindings.set(Object.fromEntries(Object.entries($canonicalGroupBindings.get()).filter(([, binding]) =>
    binding.connectionId !== connectionId || binding.profile !== profile || binding.roomId !== roomId)))
  refreshGatewayGroupRooms()
}

/** The key of a room on a route: `canonical:<connection>:<profile>:<room_id>`. Exported so callers
 *  outside the registry (History) can test a room against `$disbandedGatewayRooms` the same way. */
export function canonicalGroupKey(route: CanonicalGroupRoute, roomId: string): string {
  return `canonical:${encodeURIComponent(route.connectionId)}:${encodeURIComponent(route.profile)}:${roomId}`
}

export function registerCanonicalGroup(route: CanonicalGroupRoute, room: CanonicalRoom, { created = false } = {}): string {
  // A native Rename (or a rename seen on refresh) moves our durable owner record too.
  const records = $groupChats.get()

  const previous = Object.entries(records).find(([, record]) => {
    const owner = record.engine

    return typeof owner === 'object' && owner.kind === 'gateway' && owner.connectionId === route.connectionId &&
      owner.profile === route.profile && owner.roomId === room.room_id
  })

  // A create never adopts a different room by name, including one added while its reply was lost.
  if (created && !previous) {
    const name = uniqueGroupChatName(room.name, new Set(liveGroupChatNames()))
    updateGroupChat(name, record => ({ ...record, roomId: room.room_id,
      engine: { kind: 'gateway', connectionId: route.connectionId, profile: route.profile, roomId: room.room_id } }), { sync: false })
  }

  if (previous && previous[0] !== room.name && !records[room.name]) {
    const renamed = { ...records, [room.name]: previous[1] }
    delete renamed[previous[0]]
    $groupChats.set(renamed)
    updateGroupChat(room.name, record => record, { sync: false })
  }

  const key = canonicalGroupKey(route, room.room_id)
  const current = $canonicalGroupBindings.get()[key]

  // The roster re-lists on a poll: an unchanged room must not wake every binding reader.
  if (current?.connectionId !== route.connectionId || current.profile !== route.profile || current.roomName !== room.name) {
    $canonicalGroupBindings.set({ ...$canonicalGroupBindings.get(), [key]: { ...route, roomId: room.room_id, roomName: room.name } })
  }

  return key
}

/** Where a group string entered. Room and group names are free text (hosted_rooms
 *  has no pattern), so a name can spell `canonical:<conn>:<profile>:<room>`
 *  exactly; the string alone cannot tell the two apart, the caller can.
 *  - 'key': minted by `registerCanonicalGroup`, or a persisted/restored tab
 *    string. Parsed as main always parsed it, so pre-existing keys keep opening.
 *  - 'name': a user-typed group name, a room record's name, a roster row. Never
 *    parsed: it resolves only through the alias for the current source. */
export type CanonicalGroupOrigin = 'key' | 'name'

/** The route `group` names when it is a key: null for a name, whatever its shape. */
export function canonicalGroupKeyRoute(group: string, origin: CanonicalGroupOrigin): ReturnType<typeof parseCanonicalGroupKey> {
  return origin === 'name' ? null : parseCanonicalGroupKey(group)
}

/** The route a `canonical:<connection>:<profile>:<room_id>` key was minted on, or null for a name.
 *  Format-only: callers holding a possible NAME go through `canonicalGroupKeyRoute`. */
export function parseCanonicalGroupKey(key: string): (CanonicalGroupRoute & { roomId: string }) | null {
  const match = /^canonical:([^:]*):([^:]*):(.+)$/.exec(key)

  if (!match) {return null}

  try {
    return { connectionId: decodeURIComponent(match[1]), profile: decodeURIComponent(match[2]), roomId: match[3] }
  } catch {
    return null
  }
}

/** The binding key for a group opened by name on one (connection, profile).
 *  A bare name is not an identity: two gateways can each hold a "Team", so a
 *  name resolved on one source must never answer for another. */
export function canonicalGroupAliasKey(route: CanonicalGroupRoute, group: string): string {
  return `alias:${encodeURIComponent(route.connectionId)}:${encodeURIComponent(route.profile)}:${group}`
}

/** The binding `group` opens on `route`: a `canonical:` key names its own route;
 *  a name only matches the alias published for the current source. */
export function canonicalGroupBindingFor(
  bindings: Record<string, CanonicalGroupBinding>,
  route: CanonicalGroupRoute,
  group: string,
  origin: CanonicalGroupOrigin
): CanonicalGroupBinding | undefined {
  return canonicalGroupKeyRoute(group, origin) ? bindings[group] : bindings[canonicalGroupAliasKey(route, group)]
}

/** #140805: bindings live in memory, so after a restart a group opened by name
 *  (roster row) or by a restored `canonical:` tab key misses. Look it up in the
 *  gateway's `groups.list`. Read-only: the caller publishes the result with
 *  `publishCanonicalGroup` only if its lookup is still current, so a superseded
 *  source's late answer never opens its room. Returns null only when the
 *  authority answered and holds no such room; a failed lookup THROWS, so the
 *  caller fails closed (retry, never mint). Same-name forks resolve to the most
 *  recently updated room (list order). */
export async function resolveCanonicalGroup(
  route: CanonicalGroupRoute,
  group: string,
  origin: CanonicalGroupOrigin
): Promise<{ authority: CanonicalGroupRoute; room: CanonicalRoom } | null> {
  const parsed = canonicalGroupKeyRoute(group, origin)
  const authority = parsed ? { connectionId: parsed.connectionId, profile: parsed.profile } : route
  const { rooms } = await discoverCanonicalGroups(authority)
  const room = parsed ? rooms.find(r => r.room_id === parsed.roomId) : rooms.find(r => r.name === group)

  return room ? { authority, room } : null
}

/** Publish a resolved room under its `canonical:` key and, for a name, under
 *  the alias scoped to the route it was resolved on. */
export function publishCanonicalGroup(
  route: CanonicalGroupRoute,
  group: string,
  resolved: { authority: CanonicalGroupRoute; room: CanonicalRoom },
  origin: CanonicalGroupOrigin
): void {
  const key = registerCanonicalGroup(resolved.authority, resolved.room)

  if (origin === 'key' && key === group) {return}
  const binding = { ...resolved.authority, roomId: resolved.room.room_id, roomName: resolved.room.name }
  const alias = canonicalGroupKeyRoute(group, origin) ? group : canonicalGroupAliasKey(route, group)
  $canonicalGroupBindings.set({ ...$canonicalGroupBindings.get(), [alias]: binding })
}

/** Every view string showing this room: its `canonical:` keys, and the name a
 *  name-opened tab and selection are recorded under (from its route-scoped alias). */
function canonicalGroupViews({ connectionId, profile, roomId }: CanonicalGroupBinding): Set<string> {
  const aliasPrefix = canonicalGroupAliasKey({ connectionId, profile }, '')
  const views = new Set<string>()

  for (const [key, binding] of Object.entries($canonicalGroupBindings.get())) {
    if (binding.connectionId === connectionId && binding.profile === profile && binding.roomId === roomId) {
      views.add(key.startsWith(aliasPrefix) ? key.slice(aliasPrefix.length) : key)
    }
  }

  return views
}

/** Close every view of a confirmed disbanded room. */
export function endCanonicalGroup(binding: CanonicalGroupBinding): void {
  canonicalGroupViews(binding).forEach(closeGroupChatMainTab)
  forgetCanonicalGroup(binding)
}

/** One gateway Group Chat as the roster lists it: its exact authority binding and
 *  the `canonical:` key the open path takes. */
export interface GatewayGroupRoom {
  binding: CanonicalGroupBinding
  key: string
  members: CanonicalRoomMember[]
  name: string
  room: CanonicalRoom
  /** Milliseconds; the room's last change, its recency in the roster. */
  updatedAt: number
}

/** Bind the room the user clicked, then hand back the key to open. Binding
 *  happens here, at the gesture, never in the list read: a slow read must not
 *  re-bind a room disbanded since, or rename one re-read since. */
export function bindGatewayGroupRoom({ binding, room }: GatewayGroupRoom): string {
  return registerCanonicalGroup(binding, room)
}

/** One room read: the rooms, and which profiles it could not reach. `unreadProfiles` is null for
 *  an older gateway's one-profile `groups.list`; for a host-wide `groups.list_all` it names the
 *  served profiles whose rooms could not be read this time (missing from `rooms`, not gone). */
export interface GatewayGroupRoomRead {
  rooms: GatewayGroupRoom[]
  unreadProfiles: null | readonly string[]
}

/** The host's rooms (`hostWide`), else the active profile's list. A gateway that predates or
 *  refuses the host-wide read (a profile-scoped connection) answers with the active profile's list. */
async function listGatewayGroupRooms(route: CanonicalGroupRoute, hostWide: boolean): Promise<GatewayGroupRoomRead> {
  let rooms: CanonicalRoom[]
  // The profiles this read could not reach (host-wide reads), or null for a one-profile read.
  let unread: null | string[] = null

  try {
    rooms = hostWide
      ? await listAllCanonicalRooms(route).then(
          answer => {
            unread = answer.unreadProfiles

            return answer.rooms
          },
          (error: unknown) => {
            // Only a missing or profile-scoped RPC warrants a narrower list.
            // On a transient failure React Query must retain the last host inventory.
            const reason = error instanceof Error ? error.message : String(error)

            if (rpcMethodMissing(error) || /permission[_ ]denied/i.test(reason)) {
              return listCanonicalRooms(route)
            }

            throw error
          }
        )
      : await listCanonicalRooms(route)
  } catch (error) {
    if (rpcMethodMissing(error)) {return { rooms: [], unreadProfiles: null }}
    throw error
  }

  const listed = rooms.map(room => {
    // Only a host-wide read names the owning profile; a one-profile list is the active profile's.
    const binding = { ...route, profile: (unread && room.profile?.trim()) || route.profile, roomId: room.room_id, roomName: room.name }

    return {
      binding,
      key: canonicalGroupKey(binding, room.room_id),
      members: room.members ?? [],
      name: room.name,
      room,
      updatedAt: (room.updated_at ?? 0) * 1000
    }
  })

  // A disbanded room this read no longer lists is gone at the gateway: stop hiding it. The read
  // answers for every profile on the connection it reached, or (older gateway) the active one.
  const answered = (key: string) =>
    unread
      ? key.startsWith(canonicalGroupKey(route, '').replace(/[^:]*:$/, '')) &&
        !unread.some(profile => key.startsWith(canonicalGroupKey({ ...route, profile }, '')))
      : key.startsWith(canonicalGroupKey(route, ''))
  const keys = new Set(listed.map(room => room.key))
  const hidden = $disbandedGatewayRooms.get()
  const kept = [...hidden].filter(key => !answered(key) || keys.has(key))

  if (kept.length !== hidden.size) {$disbandedGatewayRooms.set(new Set(kept))}

  return { rooms: listed, unreadProfiles: unread }
}

const ROOMS_KEY = [ID, 'gateway-group-rooms']
// Older hosts' SDK has no shell read: they run the classic shell.
const usePortalShell = 'usePortalShell' in sdk ? sdk.usePortalShell : undefined

/** Gateway Group Chats for the Bots roster, kept current without a refresh
 *  button: re-read on a poll, on every socket/source change and after a
 *  create or disband here. A failed read keeps the last good list (the roster
 *  shows rooms, never a transport error); a window whose connection has no
 *  registry id cannot bind a room to an authority, so it lists none. */
export function useGatewayGroupRoomRead(): GatewayGroupRoomRead {
  // Host-wide only in the redesign, whose sidebar lists every agent's rooms; classic lists the
  // active profile's, as it always has.
  const hostWide = usePortalShell?.() ?? false
  const connectionId = useValue(host.state.connectionId)
  const profile = useValue(host.state.gatewayProfile)
  const gateway = useValue(host.state.gateway)
  const revision = useValue($canonicalGroupListRevision)
  const disbanded = useValue($disbandedGatewayRooms)

  const { data, refetch } = useQuery({
    queryKey: [...ROOMS_KEY, connectionId, profile, hostWide],
    enabled: Boolean(connectionId && profile) && gateway === 'open',
    queryFn: () => listGatewayGroupRooms({ connectionId: connectionId!, profile }, hostWide),
    refetchInterval: 10_000,
    retry: false,
    // Always stale, so the socket reopening (boot, reconnect, wake) re-reads at once.
    staleTime: 0
  })

  // A create or disband here re-reads now; a failed re-read keeps the last good list.
  useEffect(() => {
    if (revision && host.state.gateway.get() === 'open') {void refetch()}
  }, [revision, refetch])

  return useMemo(
    () =>
      connectionId && data
        ? { rooms: data.rooms.filter(room => !disbanded.has(room.key)), unreadProfiles: data.unreadProfiles }
        : NO_ROOM_READ,
    [connectionId, data, disbanded]
  )
}

const NO_ROOM_READ: GatewayGroupRoomRead = { rooms: [], unreadProfiles: null }

/** The rooms of {@link useGatewayGroupRoomRead}. */
export function useGatewayGroupRooms(): GatewayGroupRoom[] {
  return useGatewayGroupRoomRead().rooms
}

/** Disband on the room's own gateway, then retire it everywhere this window shows it.
 *  A refusal rejects before anything is dropped, so the row stays and the confirm shows why. */
export async function disbandGatewayGroupRoom(room: GatewayGroupRoom, doneMessage: string, labels: CanonicalGroupMessages): Promise<void> {
  if (!await disbandCanonicalGroup(room.binding, labels)) {throw new Error(labels.disbandUnconfirmed)}
  // Collect before forgetting: the bindings are the only record of which views alias this room.
  canonicalGroupViews(room.binding).add(room.key).forEach(closeGroupChatMainTab)
  forgetCanonicalGroup(room.binding)
  host.notify({ kind: 'success', message: doneMessage })
}
