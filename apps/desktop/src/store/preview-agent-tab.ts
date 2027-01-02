/**
 * The Browser tab each agent works in for the length of its turn, by runtime id.
 *
 * What the user looks at says which page they mean when they ask. It must not
 * decide where the next click lands: they are free to look at another tab while
 * the agent works. So a turn's first look at a page keeps that tab, until the
 * agent opens another one or the next turn starts. When the user closes it, or
 * it is out of the agent's reach for now, the agent is told that nothing is open
 * instead of moving on to the tab beside it.
 */

import { previewTabInAnyProfile, type PreviewTarget } from './preview'
import type { OwnerIdentity } from './preview-ownership'

interface Kept {
  id: string
  /** Its last web page, while it works in an HTML file: the next address goes back in there. */
  webId?: string
}

const kept = new Map<string, Kept>()
const closedByUser = new Set<string>()

type Runtime = null | string | undefined

/** The agent whose tab is kept. Not a group-chat bot: no window hears its turns start, so it would
 *  still be on that tab at the user's next message. */
export const turnAgent = (runtimeId: Runtime, who: OwnerIdentity): Runtime => (who.room ? null : runtimeId)

/** The tab this agent works in, among the `open` ones it may see: null when it cannot use that one,
 *  undefined when it has none and goes by what is in front. */
export function agentTabAmong<T extends { id: string }>(runtimeId: Runtime, open: readonly T[]): null | T | undefined {
  const id = runtimeId ? kept.get(runtimeId)?.id : undefined

  if (id === undefined) {
    return undefined
  }

  return open.find(tab => tab.id === id) ?? (closedByUser.has(id) || previewTabInAnyProfile(id) ? null : undefined)
}

/** The tab an agent's next address goes into: its own web page, or a new tab (undefined) when it has
 *  none left. `front` decides only for an agent that has not used a page this turn. */
export function agentPageOr<T extends { id: string }>(
  runtimeId: Runtime,
  open: readonly T[],
  front: () => T | undefined
): T | undefined {
  if (agentTabAmong(runtimeId, open) === undefined) {
    return front()
  }

  return open.find(tab => tab.id === kept.get(runtimeId ?? '')?.webId)
}

/** Keep `tab` if it shows a page. Anything else has nothing to click, and frees the agent. */
export function keepAgentTab(runtimeId: Runtime, { id, target }: { id: string; target: PreviewTarget }): void {
  const webId = kept.get(runtimeId ?? '')?.webId
  freeAgentTab(runtimeId)

  if (runtimeId && (target.kind === 'url' || target.previewKind === 'html')) {
    kept.set(runtimeId, { id, webId: target.kind === 'url' ? id : webId })
  }
}

export function freeAgentTab(runtimeId: Runtime): void {
  const id = kept.get(runtimeId ?? '')?.id
  kept.delete(runtimeId ?? '')

  if (id && ![...kept.values()].some(other => other.id === id)) {
    closedByUser.delete(id)
  }
}

export function noteUserClosedTabs(ids: Iterable<string>): void {
  const working = new Set([...kept.values()].map(({ id }) => id))

  for (const id of ids) {
    if (working.has(id)) {
      closedByUser.add(id)
    }
  }
}

/** The agent's click opened a page in a new tab: it goes on there. */
export function moveAgentTab(from: string, to: string): void {
  for (const [runtimeId, { id }] of kept) {
    if (id === from) {
      kept.set(runtimeId, { id: to, webId: to })
    }
  }
}
