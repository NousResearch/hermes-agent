import * as sdk from '@hermes/plugin-sdk'
import { atom, host, useQuery, useValue } from '@hermes/plugin-sdk'
import { useEffect, useMemo } from 'react'

import type { CanonicalGroupMessages } from './canonical-group-locales'
import { disbandCanonicalGroup, discoverCanonicalGroups, listAllCanonicalRooms, listCanonicalRooms } from './canonical-groups'
import type { CanonicalGroupBinding, CanonicalGroupRoute, CanonicalRoom, CanonicalRoomMember } from './canonical-groups'
import { cachedUnionRoster } from './data'
import { $groupChats, uniqueGroupChatName, updateGroupChat } from './group-chat'
import { gatewayGroupEngine } from './group-engine'
import { liveGroupChatNames } from './group-membership'
import { closeGroupChatMainTab, groupChatMainTabs, groupOpenOrigin } from './group-panes'
import { slugifyProfileName } from './labels'
import { forgetRoomsExcept, lastRooms, rememberRooms } from './last-known-rooms'
import { rpcMethodMissing } from './rpc-errors'
import { ID, isRelayedBrowserSecondaryWindow } from './shared'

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

/** The machine hosting the group chat in workspace pane `paneId`: its gateway's connection, or this
 *  device for a room Desktop itself runs. Null when the pane is not a group chat. */
export function groupPaneConnection(paneId: null | string): null | string {
  const prefix = `plugin-workspace:${ID}:group:`

  if (!paneId?.startsWith(prefix)) {return null}
  const group = [...groupChatMainTabs.keys()].find(name => prefix + slugifyProfileName(name) === paneId) ?? ''
  const home = canonicalGroupKeyRoute(group, groupOpenOrigin(group)) ?? gatewayGroupEngine($groupChats.get()[group]).engine

  return home?.connectionId || 'local'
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
  /** Connection label when this room was read from another route. */
  sourceLabel?: string
  /** Its machine did not answer the last read: this is the last list it gave. */
  offline?: boolean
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
          () => listCanonicalRooms(route)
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

// Rooms on the other routes move rarely and each read dials a secondary socket: poll them slower.
const OTHER_ROUTES_POLL_MS = 30_000
// One unreachable gateway must not hold back every other gateway's rooms.
const OTHER_ROUTE_DEADLINE_MS = 8_000
const NO_OTHER_ROOMS: GatewayGroupRoom[] = []

interface OtherGatewayRoute extends CanonicalGroupRoute {
  label: string
}

/** Every (connection, profile) this desktop holds a route to, labelled. A room lives on one
 *  gateway under one profile, so a window on another connection lists it only by asking there.
 *  `saved` names every saved connection, also one that is off and so has no route (empty: unknown). */
async function gatewayGroupRoutes(): Promise<{ routes: OtherGatewayRoute[]; saved: ReadonlyMap<string, string> }> {
  const labels = new Map<string, string>()

  // A relayed Webapp pop-out reaches only its pinned gateway: the opener tab lists the others.
  if (isRelayedBrowserSecondaryWindow() || typeof host.profileRoutes !== 'function') {return { routes: [], saved: labels }}
  const raw: unknown = await host.profileRoutes()

  if (typeof host.connections === 'function') {
    try {
      const rows: unknown = await host.connections()
      const list = Array.isArray(rows) ? rows : (rows as { connections?: unknown[] } | null)?.connections

      for (const row of Array.isArray(list) ? list as { id?: unknown; label?: unknown }[] : []) {
        if (row?.id) {labels.set(String(row.id), String(row.label || '').trim() || String(row.id))}
      }
    } catch {
      // No registry labels on this shell: rooms are named by connection id.
    }
  }

  const routes = new Map<string, OtherGatewayRoute>()

  for (const route of Array.isArray(raw) ? raw as { connectionId?: unknown; profile?: unknown; targetProfile?: unknown }[] : []) {
    const connectionId = String(route?.connectionId || '').trim()
    const profile = String(route?.targetProfile || route?.profile || '').trim()

    if (connectionId && profile) {
      routes.set(canonicalGroupKey({ connectionId, profile }, ''), { connectionId, profile, label: labels.get(connectionId) || connectionId })
    }
  }

  return { routes: [...routes.values()], saved: labels }
}

/** A machine the roster knows is off, or an SSH one nothing has dialed yet: a poll never dials it. */
function undialed(connectionId: string): 'idle' | 'offline' | undefined {
  const source = cachedUnionRoster()?.sources?.find(row => row.connectionId === connectionId)

  return source?.error === 'connect-on-demand' ? 'idle' : source?.reachable === false ? 'offline' : undefined
}

const withinDeadline = <T,>(read: Promise<T>) => {
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error('group list deadline')), OTHER_ROUTE_DEADLINE_MS) })

  return Promise.race([read, deadline]).finally(() => clearTimeout(timer))
}

/** A read's rooms, with the last known ones of the profiles it could not reach. */
function withUnreadRooms(connectionId: string, { rooms, unreadProfiles }: GatewayGroupRoomRead): GatewayGroupRoom[] {
  return [...rooms, ...lastRooms(connectionId).filter(({ binding }) => unreadProfiles?.includes(binding.profile))]
}

/** Every room of one other machine: its host-wide list, or each profile's own where it has none. */
async function listMachineRooms(routes: OtherGatewayRoute[]): Promise<GatewayGroupRoom[]> {
  const main = routes.find(route => route.profile === 'default') ?? routes[0]
  const read = await listGatewayGroupRooms(main, true)

  if (read.unreadProfiles !== null) {return withUnreadRooms(main.connectionId, read)}
  const rest = await Promise.all(routes.filter(route => route !== main).map(route => listGatewayGroupRooms(route, false)))

  return [read, ...rest].flatMap(({ rooms }) => rooms)
}

/** Another machine's rooms now, or its last known ones while it does not answer. */
async function readMachineRooms(connectionId: string, routes: OtherGatewayRoute[]): Promise<GatewayGroupRoom[]> {
  const named = (rooms: GatewayGroupRoom[], offline: boolean) => rooms.map(room => ({ ...room, sourceLabel: routes[0].label, offline }))
  const skipped = undialed(connectionId)

  if (skipped) {return named(lastRooms(connectionId), skipped === 'offline')}

  try {
    const rooms = await withinDeadline(listMachineRooms(routes))
    rememberRooms(connectionId, rooms)

    return named(rooms, false)
  } catch {
    return named(lastRooms(connectionId), true)
  }
}

/** The other machines' rooms, and (classic, whose list is one profile's) this machine's other profiles'. */
async function listOtherGatewayGroupRooms(active: CanonicalGroupRoute, hostWide: boolean): Promise<GatewayGroupRoom[]> {
  const machines = new Map<string, OtherGatewayRoute[]>()
  const { routes, saved } = await gatewayGroupRoutes()

  for (const route of routes) {
    machines.set(route.connectionId, [...machines.get(route.connectionId) ?? [], route])
  }

  if (saved.size) {forgetRoomsExcept([...saved.keys(), ...machines.keys(), active.connectionId])}

  // A saved machine that is off when Desktop starts has no route: only its last known rooms.
  const off = [...saved].filter(([id]) => id !== active.connectionId && !machines.has(id)).flatMap(([id, sourceLabel]) =>
    lastRooms(id).map(room => ({ ...room, sourceLabel, offline: undialed(id) !== 'idle' })))

  const siblings = hostWide ? [] : (machines.get(active.connectionId) ?? []).filter(route => route.profile !== active.profile)
  machines.delete(active.connectionId)

  const [own, others] = await Promise.all([
    Promise.all(siblings.map(route => withinDeadline(listGatewayGroupRooms(route, false)).then(read => read.rooms, () => NO_OTHER_ROOMS))),
    Promise.all([...machines].map(([connectionId, routes]) => readMachineRooms(connectionId, routes)))
  ])

  return [...own, ...others, off].flat()
}

/** The other machines' rooms, on their own slower poll and revision re-read, each with its machine's
 *  label. Not gated on the active socket: another gateway's rooms stay listed while this one reconnects. */
export function useOtherMachineRooms(): GatewayGroupRoom[] {
  const hostWide = usePortalShell?.() ?? false
  const connectionId = useValue(host.state.connectionId)
  const profile = useValue(host.state.gatewayProfile)
  const revision = useValue($canonicalGroupListRevision)
  const disbanded = useValue($disbandedGatewayRooms)

  const { data, refetch } = useQuery({
    queryKey: [...ROOMS_KEY, 'other-routes', connectionId, profile, hostWide],
    enabled: Boolean(connectionId && profile),
    queryFn: () => listOtherGatewayGroupRooms({ connectionId: connectionId!, profile }, hostWide),
    refetchInterval: OTHER_ROUTES_POLL_MS,
    retry: false,
    staleTime: 0
  })

  useEffect(() => {
    if (revision) {void refetch()}
  }, [revision, refetch])

  return useMemo(() => (data ?? NO_OTHER_ROOMS).filter(room => !disbanded.has(room.key)), [data, disbanded])
}

/** `rooms` once each, the first listing of a room winning: a gateway answers for one under several of
 *  its profiles, and two saved connections can reach the same gateway. */
export function distinctGatewayRooms(rooms: GatewayGroupRoom[]): GatewayGroupRoom[] {
  const seen = new Set<string>()

  return rooms.filter(({ binding, room }) => {
    const identity = `${room.authority_gateway_id || binding.connectionId}\n${binding.roomId}`

    return !seen.has(identity) && Boolean(seen.add(identity))
  })
}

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
    queryFn: async () => {
      const read = await listGatewayGroupRooms({ connectionId: connectionId!, profile }, hostWide)

      // Known already when the window moves to another machine and this one stops answering.
      if (read.unreadProfiles) {rememberRooms(connectionId!, withUnreadRooms(connectionId!, read))}

      return read
    },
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

/** Gateway Group Chats for the Bots roster: the active route's rooms plus every other route's,
 *  each carrying its own (connection, profile) binding so it opens on its own gateway. */
export function useGatewayGroupRooms(): GatewayGroupRoom[] {
  const connectionId = useValue(host.state.connectionId)
  const active = useGatewayGroupRoomRead().rooms
  const other = useOtherMachineRooms()

  return useMemo(() => connectionId ? distinctGatewayRooms([...active, ...other]) : [], [connectionId, active, other])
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
