import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import type { PortalProject } from '@/store/portal-projects'
import type { PortalMembershipUndoTarget } from '@/store/portal-projects-sync'

/** One checked search hit: a chat identified by the machine and agent that own it, never by id alone
 *  (the same id can exist on two machines or under two agents). */
export interface SearchMoveHit {
  owner: AgentSidebarOwner
  ownerLabel: string
  sessionId: string
  title: string
}

/** A destination project, which belongs to exactly one agent. */
export interface SearchMoveTarget {
  owner: AgentSidebarOwner
  ownerLabel: string
  project: Pick<PortalProject, 'backend' | 'id' | 'name' | 'path'>
}

/** What the preview says each checked chat will do: move, or why it stays where it is. */
export type SearchMoveVerdict = 'already-there' | 'busy' | 'move' | 'other-agent'

export type SearchMoveStatus = 'failed' | 'moved' | 'skipped'

export interface SearchMoveItem {
  hit: SearchMoveHit
  verdict: SearchMoveVerdict
}

export interface SearchMoveOutcome extends SearchMoveItem {
  status: SearchMoveStatus
  /** Present only for a chat this move actually moved: Undo restores exactly those. */
  undo?: PortalMembershipUndoTarget
}

/** Checked chats grouped by the agent that owns them, in the order they were checked. */
export interface SearchMoveGroup<T extends SearchMoveItem = SearchMoveItem> {
  items: T[]
  ownerKey: string
  ownerLabel: string
}

export interface SearchMoveProbe {
  /** Whether the chat is mid-turn (working, delegating, waiting for an answer). */
  busy: (hit: SearchMoveHit) => boolean
  currentProjectId: (hit: SearchMoveHit) => null | string
}

export interface SearchMoveWriter extends SearchMoveProbe {
  /** Move one chat; return its Undo target, 'busy' if a turn started, or null on failure. */
  move: (hit: SearchMoveHit, target: SearchMoveTarget) => Promise<'busy' | null | PortalMembershipUndoTarget>
}

export const hitKey = (hit: Pick<SearchMoveHit, 'owner' | 'sessionId'>) =>
  JSON.stringify([agentSidebarKey(hit.owner), hit.sessionId])

/** Judge each checked chat against the destination. A project only holds its own agent's chats, so
 *  another agent's chat is refused rather than crossing machines or agents. */
export function verdictFor(hit: SearchMoveHit, target: SearchMoveTarget, probe: SearchMoveProbe): SearchMoveVerdict {
  if (agentSidebarKey(hit.owner) !== agentSidebarKey(target.owner)) {
    return 'other-agent'
  }

  if (probe.busy(hit)) {
    return 'busy'
  }

  return probe.currentProjectId(hit) === target.project.id ? 'already-there' : 'move'
}

function groupByOwner<T extends SearchMoveItem>(items: T[]): SearchMoveGroup<T>[] {
  const groups = new Map<string, SearchMoveGroup<T>>()

  for (const item of items) {
    const ownerKey = agentSidebarKey(item.hit.owner)
    const group = groups.get(ownerKey)

    if (group) {
      group.items.push(item)
    } else {
      groups.set(ownerKey, { items: [item], ownerKey, ownerLabel: item.hit.ownerLabel })
    }
  }

  return [...groups.values()]
}

/** The preview: nothing is written. */
export function planSearchMove(
  hits: SearchMoveHit[],
  target: SearchMoveTarget,
  probe: SearchMoveProbe
): SearchMoveGroup[] {
  return groupByOwner(hits.map(hit => ({ hit, verdict: verdictFor(hit, target, probe) })))
}

/** Move the checked chats one by one. Each is judged again right before its write, so a chat that
 *  started a turn after the preview is skipped too; a write that does not land is reported as failed. */
export async function applySearchMove(
  hits: SearchMoveHit[],
  target: SearchMoveTarget,
  writer: SearchMoveWriter
): Promise<SearchMoveGroup<SearchMoveOutcome>[]> {
  const outcomes: SearchMoveOutcome[] = []

  for (const hit of hits) {
    const verdict = verdictFor(hit, target, writer)

    if (verdict !== 'move') {
      outcomes.push({ hit, status: 'skipped', verdict })
      continue
    }

    const undo = await writer.move(hit, target).catch(() => null)
    if (undo === 'busy') {
      outcomes.push({ hit, status: 'skipped', verdict: 'busy' })
      continue
    }

    outcomes.push(undo ? { hit, status: 'moved', undo, verdict } : { hit, status: 'failed', verdict })
  }

  return groupByOwner(outcomes)
}

export type SearchUndoStatus = 'kept' | 'restored'

/** Undo only the chats this move moved. A chat changed again since (moved elsewhere, edited on
 *  another device) is kept as it is now: `restore` refuses it and it reads as kept. */
export async function undoSearchMove(
  groups: SearchMoveGroup<SearchMoveOutcome>[],
  restore: (hit: SearchMoveHit, undo: PortalMembershipUndoTarget) => Promise<boolean>
): Promise<Map<string, SearchUndoStatus>> {
  const result = new Map<string, SearchUndoStatus>()

  for (const outcome of groups.flatMap(group => group.items)) {
    if (outcome.status === 'moved' && outcome.undo) {
      const ok = await restore(outcome.hit, outcome.undo).catch(() => false)
      result.set(hitKey(outcome.hit), ok ? 'restored' : 'kept')
    }
  }

  return result
}
