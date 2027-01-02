/**
 * Who touched a Browser tab last: the user or the agent. Both click and type
 * through the same trusted input, so a page alone cannot tell; the pane notes
 * each side here, and only the user's navigations become recent pages.
 */

/** An agent's own click comes back from the page as input; ignore it for this long. */
const AGENT_ECHO_MS = 1_000
const OPEN_MARK_MS = 10_000

const userLast = new Map<string, boolean>()
const agentAt = new Map<string, number>()
const agentWatchers = new Map<string, () => void>()
const userOpens = new Map<string, { at: number; tabId?: string }>()

export function noteUserTouch(tabId: string): void {
  userLast.set(tabId, true)
}

export function noteAgentTouch(tabId: string): void {
  userLast.set(tabId, false)
  agentAt.set(tabId, Date.now())
  agentWatchers.get(tabId)?.()
}

/** Calls `run` just before the agent does something in `tabId`. */
export function watchAgentTouch(tabId: string, run: () => void): () => void {
  agentWatchers.set(tabId, run)

  return () => {
    if (agentWatchers.get(tabId) === run) {
      agentWatchers.delete(tabId)
    }
  }
}

/** Input reaching the page now may be the agent's own. */
export const agentTouchedJustNow = (tabId: string): boolean => Date.now() - (agentAt.get(tabId) ?? 0) <= AGENT_ECHO_MS

/** The page reported real input. */
export function notePageInput(tabId: string): void {
  if (!agentTouchedJustNow(tabId)) {
    noteUserTouch(tabId)
  }
}

export const userTouchedLast = (tabId: string): boolean => userLast.get(tabId) === true

/** The user is opening `url` in the Browser from elsewhere in the app (a link, a menu). */
export function noteUserOpen(url: string): void {
  userOpens.set(url, { at: Date.now() })
}

/** A tab was pointed at `url` from outside: by the user when marked above,
 *  otherwise by the agent or by a restored tab. The mark is good for one tab,
 *  which may ask twice: a pane can mount more than once. */
export function noteTabOpened(tabId: string, url: string): void {
  const mark = userOpens.get(url)
  const byUser = mark !== undefined && (mark.tabId ?? tabId) === tabId && Date.now() - mark.at < OPEN_MARK_MS

  userLast.set(tabId, byUser)

  if (byUser) {
    mark.tabId = tabId
  } else if (mark && Date.now() - mark.at >= OPEN_MARK_MS) {
    userOpens.delete(url)
  }
}
