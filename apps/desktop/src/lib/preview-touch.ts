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
const userOpens = new Map<string, number>()

export function noteUserTouch(tabId: string): void {
  userLast.set(tabId, true)
}

export function noteAgentTouch(tabId: string): void {
  userLast.set(tabId, false)
  agentAt.set(tabId, Date.now())
}

/** The page reported real input. */
export function notePageInput(tabId: string): void {
  if (Date.now() - (agentAt.get(tabId) ?? 0) > AGENT_ECHO_MS) {
    noteUserTouch(tabId)
  }
}

export const userTouchedLast = (tabId: string): boolean => userLast.get(tabId) === true

/** The user is opening `url` in the Browser from elsewhere in the app (a link, a menu). */
export function noteUserOpen(url: string): void {
  userOpens.set(url, Date.now())
}

/** A tab was pointed at `url` from outside: by the user when marked above,
 *  otherwise by the agent or by a restored tab. */
export function noteTabOpened(tabId: string, url: string): void {
  userLast.set(tabId, Date.now() - (userOpens.get(url) ?? 0) < OPEN_MARK_MS)
  userOpens.delete(url)
}
