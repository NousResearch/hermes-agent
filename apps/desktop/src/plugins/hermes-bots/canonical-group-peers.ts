import { atom, host, randomUuid } from '@hermes/plugin-sdk'

import { groupAdvertisedMethods, type GroupMethods } from './canonical-group-capabilities'
import type { CanonicalGroupMessages } from './canonical-group-locales'
import { registerCanonicalGroup } from './canonical-group-registry'
import {
  canonicalGroupRequest,
  canonicalGroupRoster,
  createRoomWithIntent,
  disbandCanonicalGroup,
  groupCreationKey,
  requireGroupName
} from './canonical-groups'
import type {
  CanonicalGroupBinding,
  CanonicalGroupRoute,
  CanonicalRoom,
  CanonicalRoomMember,
  GroupCreationIntent
} from './canonical-groups'
import { uniqueGroupChatName } from './group-chat'
import { liveGroupChatNames } from './group-membership'
import { resolveBotConnectionRoute } from './routing'
import type { GroupMember, ProfileRoute, RosterRow } from './types'

/** Bots from other connections in a gateway Group Chat. Where the home has that machine saved, one call
 *  (`groups.peer.seat`) has the home seat the member and keep its access by itself. Otherwise (an older
 *  Hermes, or an advertised address) Desktop runs the one-time setup (#130790) and keeps no grant. The room is created on this connection's gateway (the home) with the member
 *  pinned to its own gateway; `groups.peer.invite` there mints a grant for that room and member, and
 *  `groups.peer.register` on the home binds it. From then on the gateways run the member's turns.
 *  A setup that stops between its steps leaves a member that has not joined: `groups.state` shows
 *  it (`driver_status.peer_routes`), and running the steps again seats it. */

/** The longest dispatch lifetime a member gateway grants, and, where it advertises
 *  `peer_renewal_horizon`, the longest horizon up to which the home may renew it. */
const LIFETIME = { ttl_seconds: 86400 }
const HORIZON = { status_ttl_seconds: 30 * 86400 }

/** Whether another connection's gateway can host a Bot in a room this connection owns, as its own
 *  `groups.capabilities` says. `gateway` is its authority id, the installation a pinned member names. */
export type PeerTargetState =
  | {
      ready: true
      gateway: string
      installationId: string
      catalogDigest: string
      renewal: boolean
      profile: string
      /** The member's machine in the HOME's own saved machines: the home seats the member over it. */
      savedConnectionId?: string
    }
  | {
      ready: false
      gateway?: string
      reason: string
      /** Its Hermes predates joining over a saved machine, so it needs an address set up by hand. */
      outdated?: boolean
    }

type Answer = Record<string, unknown> & { room_link?: Record<string, any>; methods?: unknown; features?: unknown }

function peerCatalogProblem(
  catalog: Record<string, any>,
  gateway: string | undefined,
  profile: string
): string | undefined {
  const listed = (field: unknown, name: string | number) => Array.isArray(field) && field.includes(name)

  // What the home's registration requires of the member's gateway (`register`, `_probe`): the catalog
  // its endpoint answers with is the pinned one, it takes text only and lends the profile asked for.
  if (!listed(catalog.protocol_versions, 2) || !listed(catalog.link_modes, 'direct')) {
    return 'peer_target_unsupported'
  }

  if (catalog.persistent_process !== true) {
    return 'persistent_process_required'
  }

  if (catalog.text !== true || catalog.attachments !== false) {
    return 'text_only_required'
  }

  if (catalog.execution_policy?.target_profile !== profile) {
    return 'peer_target_unsupported'
  }

  if (
    catalog.endpoint?.available !== true ||
    typeof catalog.endpoint.url !== 'string' ||
    !catalog.endpoint.url.trim()
  ) {
    return 'endpoint_required'
  }

  if (
    !gateway ||
    catalog.installation_id !== gateway ||
    typeof catalog.catalog_digest !== 'string' ||
    !catalog.catalog_digest
  ) {
    return 'room_link_unavailable'
  }
}

/** `groups.capabilities` of the gateway lending `profile`: whether it can seat that Bot here. */
export function peerTargetState(value: unknown, profile: string): PeerTargetState {
  const answer: Answer = value && typeof value === 'object' ? (value as Answer) : {}
  const gateway =
    typeof answer.authority_gateway_id === 'string' && answer.authority_gateway_id
      ? answer.authority_gateway_id
      : undefined
  const listed = (field: unknown, name: string | number) => Array.isArray(field) && field.includes(name)
  const outdated = !listed(answer.features, 'saved_machine_link')
  const refused = (reason: string): PeerTargetState => ({
    ready: false,
    reason,
    ...(gateway ? { gateway } : {}),
    ...(outdated ? { outdated } : {})
  })

  if (!listed(answer.methods, 'groups.peer.invite')) {
    return refused('peer_invite_unsupported')
  }
  const link = answer.room_link

  if (link?.enabled !== true) {
    return refused(typeof link?.reason === 'string' && link.reason ? link.reason : 'room_link_unavailable')
  }
  const catalog = link.catalog ?? {}

  const problem = peerCatalogProblem(catalog, gateway, profile)

  if (problem || !gateway) {
    return refused(problem || 'room_link_unavailable')
  }

  return {
    ready: true,
    gateway,
    installationId: gateway,
    catalogDigest: catalog.catalog_digest,
    renewal: listed(answer.features, 'peer_renewal_horizon'),
    profile
  }
}

/** A Bot's own connection route when it is a Bot another connection's room could seat: on another
 *  connection than `home`, consistently. Any profile that connection's gateway serves can be lent. */
export function peerRoute(bot: Partial<RosterRow> | null | undefined, home: null | string): null | ProfileRoute {
  const { route } = resolveBotConnectionRoute(bot)

  if (bot?.ghost || !route || !home) {
    return null
  }

  return route.connectionId !== home && (!bot?.connectionId || bot.connectionId === route.connectionId) ? route : null
}

/** A lender answers per profile (`room_link` is the asked profile's catalog), so checks are kept per
 *  connection and profile. */
export const peerTargetKey = (route: Pick<ProfileRoute, 'connectionId' | 'targetProfile'>) =>
  JSON.stringify([route.connectionId, route.targetProfile])

function peerRequest<T>(route: ProfileRoute, method: string, params: Record<string, unknown> = {}): Promise<T> {
  return host.requestProfile<T>(route, method, { ...params, profile: route.targetProfile })
}

/** Whether a gateway seats members over the machines it has saved itself. */
export function seatsSavedMachines(snapshot: unknown): boolean {
  const methods = groupAdvertisedMethods(snapshot)

  return Boolean(methods?.has('groups.peer.reachable') && methods.has('groups.peer.seat'))
}

/** The home may have to start a sleeping Hermes Cloud machine first; its own limits are just under these. */
const REACH_TIMEOUT_MS = 100_000
const SEAT_TIMEOUT_MS = 250_000

interface ReachableMachine {
  ready?: unknown
  reason?: unknown
  installation_id?: unknown
  catalogs?: Record<string, { catalog_digest?: unknown } | undefined>
}

/** Which of the Bots' machines `home` reaches by itself, keyed like the lender checks. Connection ids
 *  are private to each computer: only This device shares this Desktop's, so on any other home a machine
 *  counts only by its installation, never because an id happens to match. */
export async function savedMachineTargets(
  home: CanonicalGroupRoute,
  snapshot: unknown,
  bots: Partial<RosterRow>[]
): Promise<ReadonlyMap<string, PeerTargetState>> {
  const wanted = bots.flatMap(bot => {
    const route = peerRoute(bot, home.connectionId)

    return route ? [{ route, installation: bot.installId ? `install:${bot.installId}` : undefined }] : []
  })

  if (!wanted.length || !seatsSavedMachines(snapshot)) {
    return new Map()
  }
  const profiles: Record<string, string[]> = {}

  // `local` is the asked gateway's own machine, wherever it runs.
  for (const { route } of wanted.filter(({ route: { connectionId } }) => connectionId !== 'local')) {
    profiles[route.connectionId] = [...new Set([...(profiles[route.connectionId] ?? []), route.targetProfile])]
  }

  const ids = Object.keys(profiles)

  // Nothing to ask about (the gateway refuses an empty list), or no answer: no saved machine was found.
  const machines = ids.length
    ? await canonicalGroupRequest<Record<string, ReachableMachine | undefined>>(
        home,
        'groups.peer.reachable',
        { connection_ids: ids, profiles },
        REACH_TIMEOUT_MS
      ).catch(() => ({}) as Record<string, ReachableMachine | undefined>)
    : {}

  return new Map(
    wanted.map(({ route, installation }) => {
      const found = installation
        ? Object.entries(machines).find(([, machine]) => machine?.installation_id === installation)
        : undefined
      const [id, machine] = found ?? [
        route.connectionId,
        home.connectionId === 'local' ? machines[route.connectionId] : undefined
      ]

      return [peerTargetKey(route), reachableTarget(id, machine, route.targetProfile, Boolean(installation && !found))]
    })
  )
}

function reachableTarget(
  id: string,
  machine: ReachableMachine | undefined,
  profile: string,
  other: boolean
): PeerTargetState {
  const digest = machine?.catalogs?.[profile]?.catalog_digest

  if (machine?.ready !== true) {
    return {
      ready: false,
      reason: typeof machine?.reason === 'string' && machine.reason ? machine.reason : 'unreachable'
    }
  }

  if (other) {
    return { ready: false, reason: 'peer_gateway_changed' }
  }

  if (typeof machine.installation_id !== 'string' || typeof digest !== 'string' || !digest) {
    return { ready: false, reason: 'room_link_unavailable' }
  }

  return {
    ready: true,
    gateway: machine.installation_id,
    installationId: machine.installation_id,
    catalogDigest: digest,
    renewal: false,
    profile,
    savedConnectionId: id
  }
}

/** Fresh lender checks immediately before creating a room. */
export async function readPeerTargets(bots: RosterRow[], home: string): Promise<ReadonlyMap<string, PeerTargetState>> {
  const routes = new Map(
    bots
      .map(bot => peerRoute(bot, home))
      .filter((route): route is ProfileRoute => route !== null)
      .map(route => [peerTargetKey(route), route])
  )

  return new Map(
    await Promise.all(
      [...routes].map(
        async ([id, route]) =>
          [
            id,
            await peerRequest(route, 'groups.capabilities').then(
              value => peerTargetState(value, route.targetProfile),
              () => ({ ready: false, reason: 'unreachable' }) as const
            )
          ] as const
      )
    )
  )
}

/** Why the last attempt to seat a member failed, per room and member, until one succeeds. In memory
 *  only: after a restart the room still shows the member as not joined, without the reason. */
export const $peerJoinErrors = atom<Record<string, unknown>>({})

export const peerJoinKey = (binding: CanonicalGroupBinding, memberId: string) =>
  JSON.stringify([binding.connectionId, binding.profile, binding.roomId, memberId])

function noteJoin(binding: CanonicalGroupBinding, memberId: string, error?: unknown) {
  const { [peerJoinKey(binding, memberId)]: _previous, ...rest } = $peerJoinErrors.get()
  $peerJoinErrors.set(error === undefined ? rest : { ...rest, [peerJoinKey(binding, memberId)]: error })
}

/** A step Desktop can tell went wrong itself, beside the gateways' own refusals. */
export class PeerJoinError extends Error {
  constructor(
    readonly reason: 'peer_connection_missing' | 'peer_gateway_changed' | 'registration_unconfirmed' | string
  ) {
    super(reason)
  }
}

interface PinnedPeer {
  kind: 'peer'
  installation_id: string
  capability_digest: string
  profile: string
}
type RoomAuthority = Pick<CanonicalRoom, 'room_id' | 'authority_gateway_id' | 'authority_epoch'>
/** `route` is absent when the home seats the member itself. */
export interface PeerSeat {
  member: CanonicalRoomMember
  route?: ProfileRoute
  renewal: boolean
  alreadyJoined?: boolean
  savedConnectionId?: string
}

const pinned = (member: CanonicalRoomMember) =>
  member.target?.kind === 'peer' ? (member.target as unknown as PinnedPeer) : null

/** Invite `seat.member` on its own gateway and register the grant on the home. The grant only
 *  passes through: if this stops halfway the member stays not joined and nothing here is owed. */
export async function seatPeer(home: CanonicalGroupBinding, room: RoomAuthority, seat: PeerSeat): Promise<void> {
  try {
    await (seat.savedConnectionId
      ? seatedByHome(home, room, seat, seat.savedConnectionId)
      : invitedAndRegistered(home, room, seat))
    seatedAt.set(peerJoinKey(home, seat.member.member_id), Date.now())
    noteJoin(home, seat.member.member_id)
  } catch (error) {
    noteJoin(home, seat.member.member_id, error)
    throw error
  }
}

/** The home reads, invites and registers the member over the machine it has saved: Desktop holds nothing. */
async function seatedByHome(
  home: CanonicalGroupBinding,
  room: RoomAuthority,
  { member }: PeerSeat,
  connectionId: string
) {
  const answer = await canonicalGroupRequest<{ registered?: unknown; reason?: unknown }>(
    home,
    'groups.peer.seat',
    {
      room_id: room.room_id,
      member_id: member.member_id,
      connection_id: connectionId
    },
    SEAT_TIMEOUT_MS
  ).catch(async error => {
    if (typeof error?.code === 'number') {
      throw error
    }

    // The reply was lost: the room says whether the member joined.
    const state = await canonicalGroupRequest<{ driver_status?: { peer_routes?: unknown } }>(home, 'groups.state', {
      room_id: room.room_id
    }).catch(() => null)

    return {
      registered: ['ready', 'connecting'].includes(
        peerMemberStates([member], state?.driver_status?.peer_routes)[0]?.status
      ),
      reason: undefined
    }
  })

  if (answer?.registered !== true) {
    throw new PeerJoinError(typeof answer?.reason === 'string' ? answer.reason : 'registration_unconfirmed')
  }
}

async function invitedAndRegistered(home: CanonicalGroupBinding, room: RoomAuthority, seat: PeerSeat) {
  const pin = pinned(seat.member)
  const { route } = seat

  if (!pin || !route || !room.authority_gateway_id || typeof room.authority_epoch !== 'number') {
    throw new PeerJoinError('peer_gateway_changed')
  }

  const invitation = await peerRequest<{
    grant?: unknown
    target_profile?: unknown
    catalog?: Record<string, any>
    endpoint?: { url?: unknown }
  }>(route, 'groups.peer.invite', {
    room_id: room.room_id,
    member_id: seat.member.member_id,
    home_install_id: room.authority_gateway_id,
    authority_gateway_id: room.authority_gateway_id,
    authority_epoch: room.authority_epoch,
    ...LIFETIME,
    ...(seat.renewal ? HORIZON : {})
  })

  // Only the gateway the room pinned the member to may answer for it, and the grant goes only to the
  // endpoint in that pinned catalog (the home refuses any other `target_url`).
  const endpoint = invitation?.catalog?.endpoint?.url

  if (
    typeof invitation?.grant !== 'string' ||
    !invitation.grant ||
    invitation.catalog?.installation_id !== pin.installation_id ||
    invitation.catalog.catalog_digest !== pin.capability_digest ||
    typeof endpoint !== 'string' ||
    invitation.endpoint?.url !== endpoint
  ) {
    throw new PeerJoinError('peer_gateway_changed')
  }

  await canonicalGroupRequest<{ registered?: unknown; target_install_id?: unknown }>(home, 'groups.peer.register', {
    room_id: room.room_id,
    member_id: seat.member.member_id,
    target_url: endpoint,
    target_profile: invitation.target_profile,
    grant: invitation.grant,
    catalog: invitation.catalog
  })
    .then(receipt => {
      if (receipt?.registered !== true || receipt.target_install_id !== pin.installation_id) {
        throw new PeerJoinError('registration_unconfirmed')
      }
    })
    .catch(async error => {
      const state = await canonicalGroupRequest<{ room?: CanonicalRoom; driver_status?: { peer_routes?: unknown } }>(
        home,
        'groups.state',
        {
          room_id: room.room_id,
          include_disbanded: true
        }
      ).catch(() => null)

      const sameRoom =
        state?.room?.room_id === room.room_id &&
        state.room.authority_gateway_id === room.authority_gateway_id &&
        state.room.authority_epoch === room.authority_epoch

      // The room ended before this grant was registered: revoke it at its gateway, so no authority
      // outlives the room. (For a live room the scope also holds its working grant: keep it.)
      if (sameRoom && state.room?.disbanded_at != null) {
        await peerRequest(route, 'groups.peer.revoke', { grant: invitation.grant }).catch(() => undefined)
        throw error
      }

      if (typeof error?.code !== 'number') {
        // Readiness can confirm a first join, but an old route cannot prove a fresh grant.
        if (
          !seat.alreadyJoined &&
          sameRoom &&
          peerMemberStates([seat.member], state?.driver_status?.peer_routes)[0]?.status === 'ready'
        ) {
          return
        }
        throw new PeerJoinError('registration_unconfirmed')
      }

      throw error
    })
}

/** Join every member at once: each invitation is its own gateway's, so a slow computer holds up no
 *  other. The members that did not join, in roster order. */
async function joinAll(members: CanonicalRoomMember[], join: (member: CanonicalRoomMember) => Promise<void>) {
  const results = await Promise.allSettled(members.map(join))

  return results.flatMap((result, index) =>
    result.status === 'rejected' ? [{ member: members[index], error: result.reason as unknown }] : []
  )
}

/** One creation attempt keeps its wire payload while the reply is uncertain. */
function createGroupWithIntent(
  route: CanonicalGroupRoute,
  name: () => string,
  members: CanonicalRoomMember[],
  intent: GroupCreationIntent,
  key: string
): Promise<CanonicalRoom> {
  return createRoomWithIntent(route, intent, key, () => ({
    room_id: randomUuid(),
    name: uniqueGroupChatName(requireGroupName(name()), new Set(liveGroupChatNames())),
    members
  }))
}

/** Create a gateway room on `route` with Bots from other connections, then seat each of those.
 *  `targets` is the chosen machine's answer (canonical-group-host.ts): a Bot whose gateway is not ready is refused before anything
 *  is created. The room exists once this returns; `unjoined` names the members not seated yet. */
export async function createGroupAcrossConnections(
  route: CanonicalGroupRoute,
  name: string,
  members: GroupMember[],
  targets: ReadonlyMap<string, PeerTargetState>,
  intent: GroupCreationIntent,
  /** The room name, from the entered one, once per request (a blank one is filled from the Bots'). */
  sentName: (name: string) => string = entered => entered
) {
  const seats: (Omit<PeerSeat, 'member'> & { gateway: string; route: ProfileRoute })[] = []

  const checked = canonicalGroupRoster(route, members, member => {
    const own = peerRoute(member, route.connectionId)
    const target = own && targets.get(peerTargetKey(own))

    if (!own || !target?.ready) {
      return undefined
    }
    seats.push({
      route: own,
      renewal: target.renewal,
      gateway: target.gateway,
      savedConnectionId: target.savedConnectionId
    })

    return target
  })

  if ('problem' in checked) {
    throw Object.assign(new Error('A gateway group needs two to six unique members its gateway can seat'), {
      canonicalGroupProblem: checked.problem
    })
  }

  const room = await createGroupWithIntent(
    route,
    () => sentName(name),
    checked.roster,
    intent,
    groupCreationKey(route, name, members)
  )

  const binding: CanonicalGroupBinding = { ...route, roomId: room.room_id }

  // A retry resends the first attempt's members: seat each one the room pinned through the Bot now
  // picked for that gateway and profile.
  const unjoined = await joinAll(room.members.filter(pinned), member => {
    const pin = pinned(member)!
    const seat = seats.find(
      ({ gateway, route: own }) => gateway === pin.installation_id && own.targetProfile === pin.profile
    )

    if (!seat) {
      const error = new PeerJoinError('peer_connection_missing')
      noteJoin(binding, member.member_id, error)

      return Promise.reject(error)
    }

    return seatPeer(binding, room, {
      member,
      route: seat.route,
      renewal: seat.renewal,
      savedConnectionId: seat.savedConnectionId
    })
  })

  return { binding, room, unjoined }
}

/** How long a usable answer waits for another connection to that computer that may grant more. */
const ROUTE_GRACE_MS = 2_000

/** How well a connection's answer serves a member pinned to `installation` and `digest`: 0 another
 *  gateway or no answer; 1 that gateway, unable to host; 2 ready with
 *  another catalog; 3 ready with the pinned one; 4 that, granting the renewal horizon too. */
function routeRank(state: PeerTargetState | null, installation: string, digest: string) {
  if (state?.gateway !== installation) {
    return 0
  }

  return !state.ready ? 1 : state.catalogDigest !== digest ? 2 : state.renewal ? 4 : 3
}

/** The best route (`routeRank`) whose gateway is `installation`, asking every route at once, so a
 *  connection that never answers holds up none of the others. The best kind wins as soon as it
 *  answers, and a usable answer gives it `ROUTE_GRACE_MS` to do so; otherwise the best answer once
 *  all have answered, so another connection to the same computer that can't host it, or a shorter
 *  grant, never wins needlessly; null when none matches. */
function routeTo(installation: string, digest: string, routes: ProfileRoute[]) {
  return new Promise<{ route: ProfileRoute; state: PeerTargetState } | null>(resolve => {
    let left = routes.length
    let best: { route: ProfileRoute; state: PeerTargetState; rank: number } | null = null
    let grace: ReturnType<typeof setTimeout> | undefined

    const finish = () => {
      clearTimeout(grace)
      resolve(best)
    }

    if (!left) {
      resolve(null)
    }

    for (const route of routes) {
      void peerRequest<unknown>(route, 'groups.capabilities')
        .then(
          value => peerTargetState(value, route.targetProfile),
          () => null
        )
        .then(state => {
          const rank = routeRank(state, installation, digest)

          if (state && rank > (best?.rank ?? 0)) {
            best = { route, state, rank }
          }

          if (best?.rank === 4 || --left === 0) {
            finish()
          } else if (best?.rank === 3) {
            grace ??= setTimeout(finish, ROUTE_GRACE_MS)
          }
        })
    }
  })
}

/** The connection this Desktop reaches `member`'s gateway on: among the roster's Bots on other
 *  connections, the one whose gateway is the installation the room pinned the member to. */
export async function findPeerSeat(
  home: CanonicalGroupRoute,
  member: CanonicalRoomMember,
  roster: Partial<RosterRow>[]
): Promise<PeerSeat> {
  const pin = pinned(member)
  const routes = new Map<string, ProfileRoute>()

  for (const bot of roster) {
    const route = peerRoute(bot, home.connectionId)

    // Only a route to the profile the room pinned can answer for this member.
    if (route && route.targetProfile === pin?.profile && !routes.has(route.connectionId)) {
      routes.set(route.connectionId, route)
    }
  }

  const found = pin && (await routeTo(pin.installation_id, pin.capability_digest, [...routes.values()]))

  if (!pin || !found) {
    throw new PeerJoinError('peer_connection_missing')
  }

  if (!found.state.ready) {
    throw new PeerJoinError(found.state.reason)
  }

  // Its gateway lends a different profile or policy now: this room's pin can never match it.
  if (found.state.catalogDigest !== pin.capability_digest) {
    throw new PeerJoinError('peer_gateway_changed')
  }

  return { member, route: found.route, renewal: found.state.renewal }
}

/** Check the room before inviting, and distinguish a first join from renewed access. */
async function peerAlreadyJoined(home: CanonicalGroupBinding, room: RoomAuthority, member: CanonicalRoomMember) {
  const answer = await canonicalGroupRequest<{
    room?: Partial<CanonicalRoom>
    driver_status?: { peer_routes?: unknown }
  }>(home, 'groups.state', {
    room_id: room.room_id,
    include_disbanded: true
  })

  if (
    answer?.room?.disbanded_at != null ||
    answer?.room?.authority_gateway_id !== room.authority_gateway_id ||
    answer?.room?.authority_epoch !== room.authority_epoch
  ) {
    throw new PeerJoinError('room_ended')
  }

  return peerMemberStates([member], answer.driver_status?.peer_routes)[0]?.status !== 'missing'
}

/** The member's machine among those the home has saved, when the home seats members over them. */
async function findSavedSeat(
  home: CanonicalGroupRoute,
  member: CanonicalRoomMember,
  roster: Partial<RosterRow>[],
  methods: GroupMethods
): Promise<PeerSeat | undefined> {
  const pin = pinned(member)
  const bots = roster.filter(
    bot =>
      pin &&
      `install:${bot.installId}` === pin.installation_id &&
      peerRoute(bot, home.connectionId)?.targetProfile === pin.profile
  )
  const targets = await savedMachineTargets(home, { methods: methods ? [...methods] : [] }, bots)

  for (const bot of bots) {
    const route = peerRoute(bot, home.connectionId)!
    const target = targets.get(peerTargetKey(route))

    if (target?.ready) {
      return { member, route, renewal: false, savedConnectionId: target.savedConnectionId }
    }
  }
}

/** Seat a member of an existing room again (Retry): over the machine it joined over (`routes`, as
 *  `groups.state` reports them), else find its connection, invite, register. That machine goes by the
 *  home's own id: this Desktop may name it differently, or not have it. One the home removed may be
 *  saved again under another id, so it is looked for. */
export async function rejoinPeer(
  binding: CanonicalGroupBinding,
  room: RoomAuthority & { members?: CanonicalRoomMember[] },
  member: CanonicalRoomMember,
  roster: Partial<RosterRow>[],
  methods?: GroupMethods,
  routes?: unknown
) {
  const { saved: savedConnectionId, reason } = peerMemberStates([member], routes)[0] ?? {}
  const known: PeerSeat | undefined =
    savedConnectionId && reason !== 'machine_removed' ? { member, renewal: false, savedConnectionId } : undefined

  const seat = await (known ? Promise.resolve(known) : findSavedSeat(binding, member, roster, methods))
    .then(saved => saved ?? findPeerSeat(binding, member, roster))
    .then(async found => {
      // Finding the member's gateway can take a while: never ask it for a grant for a room that ended.
      return { ...found, alreadyJoined: await peerAlreadyJoined(binding, room, member) }
    })
    .catch(error => {
      noteJoin(binding, member.member_id, error)
      throw error
    })

  await seatPeer(binding, room, seat)
}

/** Replace a frozen roster only after every remaining peer has joined the new room. */
export async function startAgainWithout(
  binding: CanonicalGroupBinding,
  room: CanonicalRoom,
  memberId: string,
  roster: Partial<RosterRow>[],
  labels: CanonicalGroupMessages,
  intent: GroupCreationIntent,
  methods?: GroupMethods,
  routes?: unknown
) {
  const members = room.members
    .filter(member => member.member_id !== memberId)
    .map(({ member_id, profile, handle, display_name, target }) => ({
      member_id,
      profile,
      handle,
      target,
      ...(display_name ? { display_name } : {})
    }))

  const next = await createGroupWithIntent(
    binding,
    () => intent.payload?.name ?? uniqueGroupChatName(room.name, new Set([room.name, ...liveGroupChatNames()])),
    members,
    intent,
    peerJoinKey(binding, memberId)
  )

  registerCanonicalGroup(binding, next, { created: true })
  const replacement: CanonicalGroupBinding = {
    connectionId: binding.connectionId,
    profile: binding.profile,
    roomId: next.room_id
  }
  const unjoined = await joinAll(next.members.filter(pinned), member =>
    rejoinPeer(replacement, next, member, roster, methods, routes)
  )

  // An unreachable member keeps the original beside its replacement; retain the reason for the UI.
  let disbandError: unknown

  const ended =
    !unjoined.length &&
    (await disbandCanonicalGroup(binding, labels, labels.peerStartWithoutKept).catch(error => {
      disbandError = error

      return false
    }))

  return { binding: replacement, room: next, unjoined, ended, disbandError }
}

/** When this Desktop last seated each member (`peerJoinKey`), in memory: after a restart, the first
 *  open of a room seats its members again. */
const seatedAt = new Map<string, number>()
/** Renewals in flight, per room (`roomKey`) and member. */
const renewing = new Map<string, Map<string, Promise<void>>>()
/** For a member whose last renewal found no connection to its gateway: the roster's other connections
 *  then. Its connection may just not have loaded, so a roster with another one tries it again at once. */
const missedWith = new Map<string, ReadonlySet<string>>()
const roomKey = (binding: CanonicalGroupBinding) =>
  JSON.stringify([binding.connectionId, binding.profile, binding.roomId])

/** A seat made here stays fresh for less than its grant's dispatch lifetime (`ttl_seconds`, one
 *  day): until then the home can still renew the grant when it sends that member a turn. A failed
 *  renewal is tried again a few minutes after it failed. */
const SEAT_FRESH_MS = 20 * 60 * 60 * 1000
const RENEW_AGAIN_MS = 5 * 60 * 1000
/** How long a send waits for its room's renewals: past the home's probe of the member's gateway
 *  (30 s, `PeerRunsHTTPClient`) and the invitation before it. The send is journaled before it waits. */
const SEND_WAIT_MS = 45_000

/** Seat again each member of another gateway whose last seat here is not fresh, when its room is open
 *  and before a send (`peerRenewalSettled`). The home can renew a grant only while the grant still
 *  allows dispatch, which it does for one day, and only when it sends the member a turn; so without
 *  this, a member left a day without a turn needs a Retry. Only joined members, or members whose access
 *  ended, are renewed: one that never joined or is away keeps its recovery row. A roster with no
 *  Bot on another connection yet (still loading) renews nothing and counts as no attempt; one without
 *  the member's connection yet is tried again as soon as it has another. A renewal that fails changes
 *  nothing the member has now. A member joined over a saved machine is the home's to keep: never here. */
export function renewPeers(
  binding: CanonicalGroupBinding,
  room: CanonicalRoom,
  routes: unknown,
  roster: Partial<RosterRow>[]
) {
  const reach = new Set(roster.flatMap(bot => peerRoute(bot, binding.connectionId)?.connectionId ?? []))

  if (!reach.size) {
    return
  }
  const now = Date.now()
  const inRoom = renewing.get(roomKey(binding)) ?? new Map<string, Promise<void>>()
  renewing.set(roomKey(binding), inRoom)

  for (const { member, status, saved } of peerMemberStates(room.members, routes)) {
    const key = peerJoinKey(binding, member.member_id)
    const missed = missedWith.get(key)
    const loaded = missed && [...reach].some(connection => !missed.has(connection))

    if (
      saved ||
      (status !== 'ready' && status !== 'needs_reauthorization') ||
      inRoom.has(member.member_id) ||
      (now - (seatedAt.get(key) ?? 0) < SEAT_FRESH_MS && !loaded)
    ) {
      continue
    }

    seatedAt.set(key, now)
    missedWith.delete(key)
    inRoom.set(
      member.member_id,
      rejoinPeer(binding, room, member, roster)
        .catch(error => {
          seatedAt.set(key, Date.now() - SEAT_FRESH_MS + RENEW_AGAIN_MS)

          if (error instanceof PeerJoinError && error.reason === 'peer_connection_missing') {
            missedWith.set(key, reach)
          }
        })
        .finally(() => inRoom.delete(member.member_id))
    )
  }
}

/** A send waits, for up to `timeoutMs`, for the renewals its room has in flight, so its turns go out
 *  under a fresh grant. */
export function peerRenewalSettled(binding: CanonicalGroupBinding, timeoutMs = SEND_WAIT_MS): Promise<void> {
  const inFlight = [...(renewing.get(roomKey(binding))?.values() ?? [])]

  if (!inFlight.length) {
    return Promise.resolve()
  }
  let timer: ReturnType<typeof setTimeout> | undefined

  return Promise.race([
    Promise.all(inFlight),
    new Promise(resolve => {
      timer = setTimeout(resolve, timeoutMs)
    })
  ]).then(() => clearTimeout(timer))
}

/** A member the room pinned to another gateway, and whether it has joined (`ready`), as `groups.state`
 *  reports its route: absent until it registers, `connecting`, `offline` (its machine cannot be reached
 *  now; its turns wait) or `needs_attention` (a person must act). A gateway that predates those says
 *  `needs_reauthorization` once access ended and `unavailable` after a failed dispatch. */
export interface PeerMemberState {
  member: CanonicalRoomMember
  status: string
  /** Why a person must act, as the gateway names it. */
  reason?: string
  /** Joined over this machine the home has saved, by the home's own id for it; the home keeps the access. */
  saved?: string
  /** Its turns that wait for its machine, where the gateway counts them. */
  queued?: number
}

export function peerMemberStates(members: CanonicalRoomMember[] = [], routes: unknown): PeerMemberState[] {
  const states = new Map<string, Omit<PeerMemberState, 'member'>>()

  for (const route of Array.isArray(routes) ? routes : []) {
    if (route && typeof route.member_id === 'string' && typeof route.status === 'string') {
      states.set(route.member_id, {
        status: route.status,
        ...(typeof route.reason === 'string' && route.reason ? { reason: route.reason } : {}),
        ...(typeof route.connection_id === 'string' && route.connection_id ? { saved: route.connection_id } : {}),
        ...(typeof route.queued === 'number' ? { queued: route.queued } : {})
      })
    }
  }

  return members
    .filter(member => pinned(member))
    .map(member => ({ member, status: 'missing', ...states.get(member.member_id) }))
}

/** Retry can reseat a stored route only when this Desktop also reaches the pinned computer. */
export function canRejoinPeer(
  binding: CanonicalGroupBinding,
  member: CanonicalRoomMember,
  roster: Partial<RosterRow>[]
): boolean {
  const pin = pinned(member)

  return (
    !!pin &&
    roster.some(
      bot =>
        `install:${bot.installId}` === pin.installation_id &&
        bot.sourceReachable !== false &&
        !bot.sourceMissing &&
        !!peerRoute(bot, binding.connectionId)
    )
  )
}

type PeerLabels = Pick<
  CanonicalGroupMessages,
  | 'peerJoinChanged'
  | 'peerJoinConnect'
  | 'peerJoinFailed'
  | 'peerJoinUnconfirmed'
  | 'peerJoinUnreachable'
  | PeerSetupKey
  | 'peerSetupGeneric'
  | 'peerAttention'
  | 'peerJoinPaused'
  | 'peerMachineRemoved'
  | 'peerSignIn'
>

const fill = (words: string, values: Record<string, string>) =>
  Object.entries(values).reduce((text, [key, value]) => text.replace(`{${key}}`, value), words)

type PeerSetupKey =
  | 'peerSetupAddress'
  | 'peerSetupApiServer'
  | 'peerSetupApprovals'
  | 'peerSetupBackground'
  | 'peerSetupRoomKey'
  | 'peerSetupRunStorage'
  | 'peerSetupUpdate'

/** What a lender's `groups.capabilities` refusal (`peerTargetState`: gateway/session_group_peers.py
 *  `room_link`, tui_gateway/methods_groups.py, or the catalog checks above) asks of its operator. */
const PEER_SETUP_TEXT: Record<string, PeerSetupKey> = {
  api_server_required: 'peerSetupApiServer',
  durable_run_storage_required: 'peerSetupRunStorage',
  gateway_roomlink_secret_unavailable: 'peerSetupRoomKey',
  execution_policy_unsupported: 'peerSetupApprovals',
  endpoint_required: 'peerSetupAddress',
  persistent_process_required: 'peerSetupBackground',
  member_update_required: 'peerSetupUpdate',
  peer_invite_unsupported: 'peerSetupUpdate',
  peer_target_unsupported: 'peerSetupUpdate',
  text_only_required: 'peerSetupUpdate',
  room_link_unavailable: 'peerSetupUpdate'
}

/** What a current Hermes can still be missing: it joins over a saved machine, with no API server or address. */
const CURRENT_SETUP = new Set<PeerSetupKey>([
  'peerSetupApprovals',
  'peerSetupBackground',
  'peerSetupRoomKey',
  'peerSetupRunStorage'
])

/** The setup advice a refusal calls for on a current Hermes, or undefined when none is a person's to follow. */
export function currentSetupKey(reason: string): PeerSetupKey | undefined {
  const key = Object.hasOwn(PEER_SETUP_TEXT, reason) ? PEER_SETUP_TEXT[reason] : undefined

  return key && (CURRENT_SETUP.has(key) || reason === 'member_update_required') ? key : undefined
}

/** The home is not signed in to that machine any more (URL, Cloud or SSH). */
export const needsSignIn = (reason: string) =>
  ['sign_in_required', 'ssh_auth_failed', 'ssh_host_key_changed', 'ssh_interactive_auth'].includes(reason)

/** Why `connection` cannot lend a Bot to a room here, and what to change there; an unknown reason
 *  gets the general setup advice, never the raw code. On an older Hermes updating it comes first: a
 *  current one joins with no setup. */
export function peerSetupText(
  reason: string,
  connection: string,
  labels: Pick<CanonicalGroupMessages, PeerSetupKey | 'peerSetupGeneric' | 'peerTargetSetup' | 'peerUpdateFirst'>,
  outdated = false
): string {
  const key = Object.hasOwn(PEER_SETUP_TEXT, reason) ? PEER_SETUP_TEXT[reason] : 'peerSetupGeneric'

  if (outdated && key !== 'peerSetupUpdate' && key !== 'peerSetupGeneric') {
    return fill(labels.peerUpdateFirst, { connection, reason: labels[key] })
  }

  return fill(labels.peerTargetSetup, { connection, reason: labels[key] })
}

/** What a person must do for a member that needs attention, in words: a known reason's own advice. */
export function peerAttentionText(reason: string | undefined, labels: PeerLabels): string {
  if (reason && needsSignIn(reason)) {
    return labels.peerSignIn
  }

  if (reason === 'machine_removed') {
    return labels.peerMachineRemoved
  }
  const key = reason && currentSetupKey(reason)

  return key ? labels.peerJoinPaused.replace('{reason}', labels[key]) : labels.peerAttention
}

/** Why `name` has not joined, in the reader's words: Desktop's own finding or the gateway's refusal
 *  (`message` is its reason on the gateway, its detail on `hermes serve`). */
export function peerJoinText(error: unknown, name: string, labels: PeerLabels): string {
  const refusal = error as { data?: { reason?: unknown; detail?: unknown }; message?: unknown; reason?: unknown } | null

  const reason =
    error instanceof PeerJoinError ? error.reason : String(refusal?.data?.reason || refusal?.message || error)

  if (reason === 'peer_connection_missing') {
    return fill(labels.peerJoinConnect, { name })
  }

  if (['peer_unreachable', 'unreachable', 'offline'].includes(reason)) {
    return fill(labels.peerJoinUnreachable, { name })
  }

  if (reason === 'registration_unconfirmed') {
    return fill(labels.peerJoinUnconfirmed, { name })
  }

  if (['peer_gateway_changed', 'peer_target_mismatch', 'peer_target_unsupported'].includes(reason)) {
    return fill(labels.peerJoinChanged, { name })
  }

  // A lender capability refusal (`findPeerSeat`) is a code; say what to change on its computer.
  if (Object.hasOwn(PEER_SETUP_TEXT, reason)) {
    return fill(labels.peerJoinFailed, { name, reason: labels[PEER_SETUP_TEXT[reason]] })
  }
  const detail = typeof refusal?.data?.detail === 'string' && refusal.data.detail ? refusal.data.detail : reason

  // A code this Desktop does not know is never shown.
  return /^[a-z0-9]+(_[a-z0-9]+)+$/.test(detail)
    ? fill(peerAttentionText(detail, labels), { name })
    : fill(labels.peerJoinFailed, { name, reason: detail })
}
