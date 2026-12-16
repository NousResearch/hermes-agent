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

/** Where one editor keeps its draft: the key, plus the tick it opened at (see `forgotten`). */
export interface InstructionDraftSlot {
  connection: string
  key: string
  opened: number
  profile: string
}

const drafts = new Map<string, InstructionDraft>()
// Bumped by every forget. `forgottenAgents` maps one agent on a connection (`[connection, profile]`)
// to the tick it was last forgotten at; `forgottenConnections` maps a connection to the tick every
// agent on it was last forgotten at, bar the profiles in `keep`. A slot opened before that is dead.
let tick = 0
const forgottenAgents = new Map<string, number>()
const forgottenConnections = new Map<string, { keep: ReadonlySet<string>; tick: number }>()

// Same split as registryBackendScopeKey: `'local'` is this machine, while a missing connection is
// the legacy profile route, which a global remote mode or a per-profile remote override points at
// another machine. Owners pin `'local'` at their source when that route is provably this machine
// (concreteInstructionsConnection), so the two meet exactly when they reach the same files. A blank
// profile is 'default' (normalizeProfileKey).
const connectionOf = (connectionId: null | string | undefined) => connectionId?.trim() || ''
const profileOf = (profile: null | string | undefined) => profile?.trim() || 'default'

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

  return { connection, key: JSON.stringify([connection, profile, projectId, folder]), opened: tick, profile }
}

export function liveInstructionSlot(slot: InstructionDraftSlot | null): slot is InstructionDraftSlot {
  if (!slot) {
    return false
  }

  const whole = forgottenConnections.get(slot.connection)
  const since = Math.max(
    whole && !whole.keep.has(slot.profile) ? whole.tick : -1,
    forgottenAgents.get(JSON.stringify([slot.connection, slot.profile])) ?? -1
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

// Marks a forget at the current tick: one agent, or every agent on the connection bar `keep`.
function markForgotten(connection: string, agent: string | undefined, keep: ReadonlySet<string>): void {
  if (agent !== undefined) {
    forgottenAgents.set(JSON.stringify([connection, agent]), tick)

    return
  }

  const previous = forgottenConnections.get(connection)

  // One record per connection: a profile kept now but not by the previous forget stays dead from then.
  for (const profile of keep) {
    if (previous && !previous.keep.has(profile)) {
      const key = JSON.stringify([connection, profile])
      forgottenAgents.set(key, Math.max(forgottenAgents.get(key) ?? -1, previous.tick))
    }
  }

  forgottenConnections.set(connection, { keep, tick })
}

// `editorsOnly`: end the editors and requests opened before now, but keep the stored drafts.
type ForgetTarget = { agent?: string; connection: string; editorsOnly?: true; keep?: ReadonlySet<string> }

function forget(targets: ForgetTarget[]): void {
  tick += 1

  for (const { agent, connection, keep } of targets) {
    markForgotten(connection, agent, keep ?? new Set())
  }

  tick += 1

  for (const check of [...watchers]) {
    check()
  }

  for (const key of [...drafts.keys()]) {
    const [draftConnection, draftProfile] = JSON.parse(key) as [string, string]

    if (
      targets.some(
        ({ agent, connection, editorsOnly, keep }) =>
          !editorsOnly &&
          draftConnection === connection &&
          (agent === undefined ? !keep?.has(draftProfile) : draftProfile === agent)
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

/** The untagged (legacy profile) route moved to another endpoint, announced before any redial:
 *  Settings applied a connection mode or a per-profile remote override (SSH included). The draft key
 *  alone cannot tell endpoint A from endpoint B for the same profile, so the old endpoint's drafts and
 *  live editors go here.
 *
 *  With `profile`: only that agent's route moved. Its untagged drafts and editors go. An explicit
 *  `'local'` editor of it shares the same backend pool, so it stops before it reaches the new
 *  endpoint, but its drafts stay: they were written against this machine's files, which did not
 *  move. With no profile: the app-wide mode moved every untagged agent except those in `keep`, which
 *  ride their own override. Registry connections (an agent of the same name on one too) and every
 *  other agent stay. */
export function forgetRouteInstructionDrafts({ keep, profile }: { keep?: Iterable<string>; profile?: null | string }) {
  if (profile !== undefined && profile !== null && profile.trim()) {
    const agent = profileOf(profile)

    forget([
      { agent, connection: connectionOf(null) },
      { agent, connection: 'local', editorsOnly: true }
    ])

    return
  }

  forget([{ connection: connectionOf(null), keep: new Set([...(keep ?? [])].map(profileOf)) }])
}
