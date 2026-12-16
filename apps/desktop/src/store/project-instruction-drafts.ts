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
// Bumped by every forget. `forgotten` maps a connection (`[connection]`) or one agent on it
// (`[connection, profile]`) to the tick it was last forgotten at; a slot opened before that is dead.
let tick = 0
const forgotten = new Map<string, number>()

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

  const since = Math.max(
    forgotten.get(JSON.stringify([slot.connection])) ?? -1,
    forgotten.get(JSON.stringify([slot.connection, slot.profile])) ?? -1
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

/** The agent `profile` on `connectionId` (with no profile: every agent there) is no longer the one
 *  its drafts were written for. Drafts of every other owner stay. */
export function forgetInstructionDrafts(connectionId: null | string | undefined, profile?: null | string): void {
  const connection = connectionOf(connectionId)
  const agent = profile === undefined ? undefined : profileOf(profile)

  tick += 1
  forgotten.set(JSON.stringify(agent === undefined ? [connection] : [connection, agent]), tick)
  tick += 1

  for (const check of [...watchers]) {
    check()
  }

  for (const key of [...drafts.keys()]) {
    const [draftConnection, draftProfile] = JSON.parse(key) as [string, string]

    if (draftConnection === connection && (agent === undefined || draftProfile === agent)) {
      drafts.delete(key)
    }
  }
}
