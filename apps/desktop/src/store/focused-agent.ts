/**
 * THE AGENT A PLUGIN IS USED FOR — the one derivation behind every host door that names "the current
 * agent" (`host.state.profile`, `focusedSessionOwner`, `focusedSessionProfile`) and the scope of a
 * plugin's own backend calls (`ctx.rest`, `ctx.socket`). ENGINEERING.md § Plugin scoping.
 *
 * `$activeGatewayProfile` is not it: that atom answers which backend the window's socket is homed on,
 * and one multiplexed backend serves every agent, so opening another agent's chat does not move it.
 * This follows the chat on screen instead — the focused stored session's owner hint or its
 * connection-qualified list row — and for a draft, the agent its Send goes to (the draft route, or the
 * profile `pinNewChatProfile` pinned while the window's socket is still on the previous agent). A row
 * with no connection belongs to the backend the window talks to. Only when no single owner is known
 * does it fall back to the window's own agent. The fallbacks live in `$pluginAgent` and nowhere else.
 */

import { computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { setPluginRequestOwner } from '@/api/plugins'

import { $connectionsRegistry } from './connection-registry-state'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  $profilesByConnection,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from './profile'
import {
  $connection,
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHints,
  knownSessionOwner,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from './session'
import { $focusedStoredSessionId, isSameChat } from './session-focus'

export interface FocusedAgentOwner {
  connectionId: string
  profile: string
}

/** The machine the window talks to; '' for a remote one without a name. */
const windowConnectionId = (connection: ReturnType<typeof $connection.get>): string =>
  String(connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')).trim()

interface ChatClaim {
  /** The one machine and agent the chat is known to belong to. */
  owner: FocusedAgentOwner | null
  /** Without a machine: the agent its rows name, on the machine the window talks to. Both null: ambiguous. */
  profile: null | string
  /** Ambiguous only: the machine of every claimant ('' for a row without one). */
  machines?: string[]
}

/** Whose chat this is by its owner hint, else its rows in whichever list holds it (recents, routines,
 *  messaging, hidden). A row without a machine claims the chat for the one the window talks to. Null when
 *  nothing names anybody. */
function claimOf(chat: string, windowMachine: string): ChatClaim | null {
  const hints = getSessionOwnerHints(chat)

  if (hints.length) {
    const [{ connectionId, profile }] = hints

    return hints.length === 1
      ? { owner: { connectionId, profile: normalizeProfileKey(profile) }, profile: null }
      : { machines: hints.map(hint => hint.connectionId.trim()), owner: null, profile: null }
  }

  const claims = new Map<string, FocusedAgentOwner>()
  let tagged = false

  for (const row of ownerLookupSessionRows().filter(candidate => sessionMatchesStoredId(candidate, chat))) {
    const connectionId = String(row.connection_id || '').trim()
    const known = connectionId ? { connectionId, profile: row.profile } : knownSessionOwner([row], chat)
    const owner = typeof known === 'string' ? { connectionId: windowMachine, profile: known } : known

    if (owner) {
      const claim = { connectionId: owner.connectionId, profile: normalizeProfileKey(owner.profile) }
      claims.set(`${claim.connectionId}::${claim.profile}`, claim)
      tagged ||= Boolean(connectionId)
    }
  }

  if (!claims.size) {
    return null
  }

  const [claim] = claims.values()

  if (claims.size > 1) {
    return { machines: [...claims.values()].map(({ connectionId }) => connectionId), owner: null, profile: null }
  }

  // Rows that name no machine themselves are no proof of one: `owner` stays null for them.
  return tagged
    ? { owner: claim, profile: null }
    : { owner: null, profile: claim.connectionId === windowMachine ? claim.profile : null }
}

let front: { chat: string; claim: ChatClaim | null; machine: string } | null = null

/**
 * Whose chat the focused one is. Unknown is not changed: a list that drops the row before the next list
 * has it, or a compression that moves the chat to a new id before a row names that id, leaves the last
 * known owner standing. It stands only while the same chat stays in front on the same machine, nothing
 * names another owner, and that agent still exists.
 */
const $focusedClaim = computed(
  [
    $focusedStoredSessionId,
    $sessions,
    $cronSessions,
    $messagingSessions,
    $unlistedSessionOwnerRows,
    $sessionOwnerHintsVersion,
    $apiRequestScope,
    $connection,
    $profilesByConnection
  ],
  (chat, _recents, _cron, _messaging, _unlisted, _hintsVersion, ambient, connection, profiles): ChatClaim | null => {
    if (!chat) {
      front = null

      return null
    }

    const shown = windowConnectionId(connection)
    const claim = claimOf(chat, shown)
    const machine = ambient.connectionId || shown

    if (!front || !isSameChat(front.chat, chat)) {
      front = { chat, claim, machine }

      return claim
    }

    front.chat = chat
    // Until boot names the machine, it is the one these rows came from.
    front.machine ||= machine

    if (claim || front.machine !== machine) {
      front.claim = front.machine === machine ? claim : null

      return claim
    }

    const { connectionId, profile } = front.claim?.owner ?? { connectionId: machine, profile: front.claim?.profile }
    const agents = profiles.get(connectionId)

    if (profile && agents?.length && !agents.some(agent => normalizeProfileKey(agent.name) === profile)) {
      front.claim = null
    }

    return front.claim
  }
)

// Kept mounted: what stood before a gap is only known if every step was seen.
$focusedClaim.listen(() => {})

/**
 * Connection-qualified owner of the focused chat. Recomputes when an owner hint lands
 * (`$sessionOwnerHintsVersion`): a chat opened from another agent's card is focused before its
 * session's hint is written, and a value read before that must not stick. Ambiguous or unresolved
 * focused ids fail closed with null.
 */
export const $focusedAgentOwner = computed(
  [
    $focusedStoredSessionId,
    $focusedClaim,
    $newChatRoute,
    $newChatProfile,
    $newChatConnectionId,
    $activeGatewayProfile,
    $connection
  ],
  (focused, claim, _route, pinned, _pinnedConnection, activeProfile, connection): FocusedAgentOwner | null =>
    focused ? (claim?.owner ?? null) : draftOwner(pinned, activeProfile, connection)
)

/** The agent a draft's Send goes to: `resolveNewChatOwnerRoute`, which reads the draft route, the
 *  `pinNewChatProfile` pin and its source (the computed above subscribes to each of them). A pin that
 *  route cannot place on a connection (the legacy profile door) still names its agent. */
function draftOwner(
  pinned: null | string,
  activeProfile: string,
  connection: ReturnType<typeof $connection.get>
): FocusedAgentOwner {
  const activeConnectionId = windowConnectionId(connection)
  const route = resolveNewChatOwnerRoute()

  return route
    ? { connectionId: route.connectionId.trim() || activeConnectionId, profile: normalizeProfileKey(route.profile) }
    : { connectionId: activeConnectionId, profile: normalizeProfileKey(pinned || activeProfile) }
}

/**
 * The (connection, profile) a plugin is used for, never unresolved: what `host.state.profile` names and
 * where `ctx.rest` / `ctx.socket` go. Without a `$focusedAgentOwner` the machine is the one requests go
 * to now, and the agent is the chat's own when its rows name one. A chat several machines or agents
 * claim is never guessed: it reads as the window's agent, on both sides.
 */
export const $pluginAgent = computed(
  [$focusedAgentOwner, $focusedClaim, $apiRequestScope, $connection],
  (owner, claim, ambient, connection): { connectionId: null | string; profile: string } => {
    if (owner) {
      return { connectionId: owner.connectionId || ambient.connectionId, profile: owner.profile }
    }

    // Requests move to the next machine before the window does; until then these rows are the last one's.
    const shown = windowConnectionId(connection)
    const switching = Boolean(ambient.connectionId && shown && ambient.connectionId !== shown)

    return {
      connectionId: ambient.connectionId,
      profile: normalizeProfileKey((!switching && claim?.profile) || ambient.profile)
    }
  }
)

/** The focused agent's profile, as plugins and this window's appearance read it. */
export const $focusedAgentProfile = computed($pluginAgent, agent => agent.profile)

/** The machine of the focused chat when it is not the one this window talks to, else ''. */
export const $focusedForeignMachine = computed([$focusedAgentOwner, $connection], (owner, connection): string => {
  const windowConnection = windowConnectionId(connection)
  const ownerConnection = (owner?.connectionId ?? '').trim()

  return windowConnection && ownerConnection !== windowConnection ? ownerConnection : ''
})

const bareAddress = (url?: string) => (url ?? '').replace(/\/+$/, '')

/** The machine this window's own requests go to: its connection id, a remote one without a name by address,
 *  '' while it is not known. */
export function windowMachineKey(): string {
  const connection = $connection.get()

  return windowConnectionId(connection) || bareAddress(connection?.baseUrl)
}

/** Whether a write on the window's own connection misses `machine`. */
function outOfReach(
  machine: string,
  connection: ReturnType<typeof $connection.get>,
  registry: ReturnType<typeof $connectionsRegistry.get>
): boolean {
  const own = windowConnectionId(connection)

  if (!machine || own || connection?.mode !== 'remote') {
    return Boolean(machine && own && machine !== own)
  }

  const saved = bareAddress(registry?.connections.find(row => row.id === machine)?.url)

  return !saved || saved !== bareAddress(connection.baseUrl)
}

/** `$focusedForeignMachine` for a write that only reaches the window's own machine. It also answers under a remote
 *  primary without a registry id (`HERMES_DESKTOP_REMOTE_URL`), where any machine the chat names is another one,
 *  this computer included, unless it is saved under the same address. A draft counts there only when its route was
 *  picked: the default one is the saved startup machine, which such a window does not use. */
export const $focusedMachineOutOfReach = computed(
  [$focusedAgentOwner, $focusedStoredSessionId, $newChatRoute, $connection, $connectionsRegistry],
  (owner, chat, route, connection, registry): string => {
    const machine = (owner?.connectionId ?? '').trim()
    const picked = Boolean(chat || route || windowConnectionId(connection))

    return picked && outOfReach(machine, connection, registry) ? machine : ''
  }
)

/** Several owners claim the focused chat and at least one is on a machine the window's own writes miss. A chat
 *  nobody claims yet, and one claimed by several agents of the window's own machine, are not in doubt. */
export const $focusedMachineInDoubt = computed(
  [$focusedClaim, $connection, $connectionsRegistry],
  (claim, connection, registry): boolean =>
    Boolean(claim?.machines?.some(machine => outOfReach(machine, connection, registry)))
)

// A chat on another gateway must not select a namesake profile for this window's theme or pet.
export const $focusedWindowProfile = computed(
  [$focusedForeignMachine, $focusedAgentProfile, $activeGatewayProfile],
  (foreign, focusedProfile, activeProfile): string => normalizeProfileKey(foreign ? activeProfile : focusedProfile)
)

// A plugin's `ctx.rest` / `ctx.socket` go to the same agent `host.state.profile` names.
setPluginRequestOwner($pluginAgent)
