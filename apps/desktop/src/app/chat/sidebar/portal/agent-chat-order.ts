import type { SessionInfo } from '@/hermes'
import type { AgentChatOrder } from '@/store/agent-sidebar-preferences'
import { sessionPinId } from '@/store/session'

export interface TurnRank {
  activity: number
  projectPage: boolean
}

export type TurnActivity = ReadonlyMap<SessionInfo, TurnRank>

const activity = (row: SessionInfo) => (row.last_active ?? row.started_at) * 1000

function orderingActivity(row: SessionInfo, turns?: TurnActivity) {
  const at = turns?.get(row)?.activity

  return at === undefined ? activity(row) : at * 1000
}

/** Break Updated ties by creation and durable id. A stable sort alone
 *  would inherit the latest tool-write order from the underlying session store. */
export function byChatActivity(turns?: TurnActivity) {
  return (a: SessionInfo, b: SessionInfo) =>
    orderingActivity(b, turns) - orderingActivity(a, turns) ||
    (turns ? b.started_at - a.started_at || sessionPinId(a).localeCompare(sessionPinId(b)) : 0)
}

/** A tool delta can copy a paged chat into recents. Keep it with its page until the turn
 *  finishes, without disturbing the already ordered main window or changing membership. */
export function orderProjectPage(rows: SessionInfo[], listed: ReadonlyMap<string, SessionInfo>, turns?: TurnActivity) {
  if (!turns) {
    return rows
  }

  const page: SessionInfo[] = []
  const main: SessionInfo[] = []

  for (const row of rows) {
    if (listed.get(row.id) !== row || turns.get(row)?.projectPage) {
      page.push(row)
    } else {
      main.push(row)
    }
  }

  return page.length ? [...main, ...page.sort(byChatActivity(turns))] : rows
}

/** An agent's chats in the order the user arranged them. The arrangement holds for the chats it
 *  names until one of them has news: a chat active since then rises above it by recency, as a new
 *  chat does, so a hand-made order never buries what just happened. Chats it does not name (an
 *  older page that loaded later) stay below, by recency. Rows arrive most recent first. */
export function orderAgentChats(
  rows: SessionInfo[],
  order: AgentChatOrder | undefined,
  turnActivity?: TurnActivity
): SessionInfo[] {
  if (!order?.ids.length) {
    return rows
  }

  const rank = new Map(order.ids.map((id, index) => [id, index]))
  const fresh: SessionInfo[] = []
  const arranged: SessionInfo[] = []
  const rest: SessionInfo[] = []

  for (const row of rows) {
    if (orderingActivity(row, turnActivity) > order.at) {
      fresh.push(row)
    } else {
      ;(rank.has(sessionPinId(row)) ? arranged : rest).push(row)
    }
  }

  arranged.sort((a, b) => rank.get(sessionPinId(a))! - rank.get(sessionPinId(b))!)

  return [...fresh, ...arranged, ...rest]
}

/** The arrangement a drag leaves: every chat of the agent in its new order, stamped no earlier than
 *  the latest of them was active (a gateway clock ahead of this one must not undo the drag).
 *  A provisional draft is not a chat: persisting its synthetic id would make the order name a row
 *  that vanishes on first send (and could reorder a later `__hermes-new-session-draft__` by it).
 *  A chat with no timestamp has no activity to stamp against, and must not turn the stamp into NaN. */
export function arrangeAgentChats(rows: readonly SessionInfo[], now = Date.now()): AgentChatOrder {
  const chats = rows.filter(row => !row.provisional)

  return { at: Math.max(now, ...chats.map(activity).filter(Number.isFinite)), ids: chats.map(row => sessionPinId(row)) }
}
