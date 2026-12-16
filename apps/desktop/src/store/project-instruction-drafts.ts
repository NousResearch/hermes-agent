// Unsaved .hermes.md edits outlive their editor (Escape, switching projects, a remount of the
// dialog), in memory only: nothing is written to disk and nothing survives an app restart.
// Each draft belongs to one explicit owner (machine + agent), project and folder, and carries the
// disk text and revision it was edited from, so a restored draft is still saved revision-checked.
// Without an explicit owner the dialog talks to whichever gateway is active when it asks, which can
// change between close and reopen, so such drafts are never kept.
//
// An owner that stops existing (its agent deleted, created afresh or renamed; its connection
// removed or pointed somewhere else) takes its drafts with it, so a same-named agent or connection
// never reopens text written for the old one. Editors opened before that moment can no longer keep
// anything, so a keystroke or a late callback from them cannot bring the old text back.
// Types-only imports: profile and connection lifecycle code calls this without import cycles.
import type { ProjectInstructionsOwner } from './project-instructions'

export interface InstructionDraft {
  content: string
  base: { content: string; revision: string }
}

/** Where one editor keeps its draft: the key, plus the tick it opened at (see `forgotten`).
 *  `untagged`: the editor's requests travel the legacy (untagged) profile route, which a Settings
 *  apply can move under the same storage identity; an explicit-token editor's route stays put.
 *  `followsPrimary`: an untagged editor, or an explicit `'local'` one Electron delegates to that
 *  route, which a move of the primary profile's own override carries along. `followsMode`: an
 *  explicit `'local'` one a global remote force-locals, which an app-wide mode change can hand to
 *  that route instead. */
export interface InstructionDraftSlot {
  connection: string
  followsMode: boolean
  followsPrimary: boolean
  key: string
  opened: number
  profile: string
  untagged: boolean
}

/** Storage identity of *profile*'s drafts on the remote its per-profile override (a Settings
 *  override or a plugin's setProfileBackend) points at, however it was reached. */
export function remoteOverrideInstructionsConnection(profile: null | string | undefined): string {
  return `@override:${profileOf(profile)}`
}

/** Storage identity of an agent reached over the legacy route while the window's primary is remote. */
export const REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION = '@remote'

const drafts = new Map<string, InstructionDraft>()
// Bumped by every forget. `forgottenAgents` maps one agent on a connection, for every route or only
// untagged ones (`[connection, profile, routes]`), to the tick it was last forgotten at;
// `forgottenConnections` maps `[connection, routes]` to the tick every agent there was last
// forgotten at. A slot opened before that is dead. `primary`: editors that follow the primary's
// route (every untagged one, plus delegated explicit 'local' ones); `mode`: force-localed explicit
// 'local' ones, which follow the app-wide mode.
type Routes = 'all' | 'mode' | 'primary' | 'untagged'
let tick = 0
const forgottenAgents = new Map<string, number>()
const forgottenConnections = new Map<string, number>()

// Storage identities (concreteInstructionsConnection): `'local'` is this machine, `@override:<p>`
// a profile's own remote override, `@remote` the remote primary, a registry id itself, and `''`
// the legacy route while a registry source in front leaves it unknown. A blank profile is
// 'default' (normalizeProfileKey).
const connectionOf = (connectionId: null | string | undefined) => connectionId?.trim() || ''
function profileOf(profile: null | string | undefined) {
  return profile?.trim() || 'default'
}

export function instructionDraftSlot(
  owner: ProjectInstructionsOwner | undefined,
  projectId: string,
  folder: string
): InstructionDraftSlot | null {
  if (!owner) {
    return null
  }

  const connection = connectionOf(owner.connectionId)
  const profile = profileOf(owner.profile)
  const route = owner.route === undefined ? owner.connectionId : owner.route
  const untagged = !route?.trim()

  return {
    connection,
    followsMode: owner.follows === 'mode',
    followsPrimary: untagged || owner.follows === 'primary',
    key: JSON.stringify([connection, profile, projectId, folder]),
    opened: tick,
    profile,
    untagged
  }
}

export function liveInstructionSlot(slot: InstructionDraftSlot | null): slot is InstructionDraftSlot {
  if (!slot) {
    return false
  }

  const routes: Routes[] = ['all']

  if (slot.untagged) {
    routes.push('untagged')
  }

  if (slot.followsPrimary) {
    routes.push('primary')
  }

  if (slot.followsMode) {
    routes.push('mode')
  }

  const since = Math.max(
    -1,
    ...routes.flatMap(r => [
      forgottenConnections.get(JSON.stringify([slot.connection, r])) ?? -1,
      forgottenAgents.get(JSON.stringify([slot.connection, slot.profile, r])) ?? -1
    ])
  )

  return since < slot.opened
}

export function readInstructionDraft(slot: InstructionDraftSlot | null): InstructionDraft | undefined {
  return liveInstructionSlot(slot) ? drafts.get(slot.key) : undefined
}

export function keepInstructionDraft(slot: InstructionDraftSlot | null, draft: InstructionDraft): void {
  if (liveInstructionSlot(slot)) {
    drafts.set(slot.key, draft)
  }
}

/** Forgets the draft only while it is still the one edited from `revision` (and, if given, holding
 *  `content`), so a save or reload finishing late never discards newer work under the same key. */
export function dropInstructionDraft(slot: InstructionDraftSlot | null, revision: string, content?: string): void {
  if (!liveInstructionSlot(slot)) {
    return
  }
  const kept = drafts.get(slot.key)

  if (kept && kept.base.revision === revision && (content === undefined || kept.content === content)) {
    drafts.delete(slot.key)
  }
}

const watchers = new Set<() => void>()

/** Pin at open/request time, before any asynchronous read or reconnect. */
export function onInstructionOwnerLost(owner: ProjectInstructionsOwner | undefined, lost: () => void) {
  const slot = instructionDraftSlot(owner, '', '')
  const check = () => {
    if (slot && !liveInstructionSlot(slot)) {
      watchers.delete(check)
      lost()
    }
  }
  watchers.add(check)
  return () => watchers.delete(check)
}

// `editorsOnly`: end the editors and requests opened before now, but keep the stored drafts.
// `routes`: only editors on that route (implies editorsOnly: drafts do not know the route).
type ForgetTarget = { agent?: string; connection: string; editorsOnly?: true; routes?: Exclude<Routes, 'all'> }

function forget(targets: ForgetTarget[]): void {
  tick += 1

  for (const { agent, connection, routes: only } of targets) {
    const routes: Routes = only ?? 'all'

    if (agent === undefined) {
      forgottenConnections.set(JSON.stringify([connection, routes]), tick)
    } else {
      forgottenAgents.set(JSON.stringify([connection, agent, routes]), tick)
    }
  }

  tick += 1

  for (const check of [...watchers]) {
    check()
  }

  for (const key of [...drafts.keys()]) {
    const [draftConnection, draftProfile] = JSON.parse(key) as [string, string]

    if (
      targets.some(
        ({ agent, connection, editorsOnly, routes }) =>
          !editorsOnly && !routes && draftConnection === connection && (agent === undefined || draftProfile === agent)
      )
    ) {
      drafts.delete(key)
    }
  }
}

/** The agent `profile` on `connectionId` (with no profile: every agent there) is no longer the one
 *  its drafts were written for. Drafts of every other owner stay. */
export function forgetInstructionDrafts(connectionId: null | string | undefined, profile?: null | string): void {
  forget([{ agent: profile === undefined ? undefined : profileOf(profile), connection: connectionOf(connectionId) }])
}

// The remote primary and the unknown legacy route moved: their drafts and editors go, and an
// untagged editor pinned as this machine stops (its next request would reach the new primary),
// while this machine's drafts and explicit-'local' editors stay.
const PRIMARY_ROUTE_TARGETS: ForgetTarget[] = [
  { connection: REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION },
  { connection: '' },
  { connection: 'local', routes: 'untagged' }
]

/** The legacy (untagged) profile route moved to another endpoint, announced before any redial:
 *  Settings applied a connection mode or a per-profile remote override (SSH included), or a plugin
 *  set or cleared a profile's backend. The storage identity alone cannot tell endpoint A from
 *  endpoint B, so the old endpoint's drafts and live editors go here.
 *
 *  With `profile`: that agent's override moved. Its `@override:<profile>` drafts and editors go
 *  (and its `''` ones); its this-machine and remote-primary editors (`'local'`, `@remote`) share the
 *  rerouted pool, so they stop, but those drafts stay: the files they were written against did not
 *  move. With `primary` (the app-wide mode, or the primary profile's own override): the remote
 *  primary moved too. Registry connections (an agent of the same name on one too), other profiles'
 *  overrides and this machine's drafts stay. */
export function forgetRouteInstructionDrafts({
  primary,
  profile
}: { primary?: boolean; profile?: null | string } = {}) {
  const targets: ForgetTarget[] = []

  if (profile?.trim()) {
    const agent = profileOf(profile)

    targets.push(
      { agent, connection: remoteOverrideInstructionsConnection(agent) },
      { agent, connection: '' },
      { agent, connection: 'local', editorsOnly: true },
      { agent, connection: REMOTE_PRIMARY_INSTRUCTIONS_CONNECTION, editorsOnly: true }
    )
  }

  if (primary || !profile?.trim()) {
    targets.push(...PRIMARY_ROUTE_TARGETS)
  }

  // The app-wide mode moved: an explicit 'local' editor a global remote force-localed is delegated
  // once that remote is off, and can then reach a remote primary override (resolveRegistryLocalRoute
  // → resolveProfileBackendRoute), so it stops too; its drafts stay, as this machine's files did.
  if (!profile?.trim()) {
    targets.push({ connection: 'local', routes: 'mode' })
  }

  // The primary profile's own override moved: an explicit 'local' editor Electron delegates to the
  // legacy route followed it (resolveRegistryLocalRoute), so it stops too; its drafts stay.
  if (primary && profile?.trim()) {
    targets.push({ connection: 'local', routes: 'primary' })
  }

  forget(targets)
}
