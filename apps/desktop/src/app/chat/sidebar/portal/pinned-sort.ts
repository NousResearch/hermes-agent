import type { SessionInfo } from '@/hermes'
import { sessionTitle } from '@/lib/chat-runtime'
import type { PinnedSortKey } from '@/store/agent-sidebar-preferences'
import { sessionPinId } from '@/store/session'

import { byChatActivity, type TurnActivity } from './agent-chat-order'

export interface PinnedSortOptions {
  /** The app's UI locale: alphabetical order follows the language the user reads. */
  locale?: string
  /** Live turn activity, so Updated ranks a chat by its latest turn, not a stray tool write. */
  turns?: TurnActivity
}

/** Titles read the way a person scans a list: case and accents fold together, embedded numbers sort
 *  naturally (2 before 10), and the collator follows the app's own locale. Titles that fold together
 *  still land in one order so a stable sort cannot swap them between renders. */
export function compareSessionTitles(locale?: string) {
  const collator = new Intl.Collator(locale, { numeric: true, sensitivity: 'base' })

  return (a: SessionInfo, b: SessionInfo): number => {
    const left = sessionTitle(a)
    const right = sessionTitle(b)
    const folded = collator.compare(left, right)

    if (folded !== 0) {
      return folded
    }

    if (left !== right) {
      return left < right ? -1 : 1
    }

    const leftId = sessionPinId(a)
    const rightId = sessionPinId(b)

    return leftId === rightId ? 0 : leftId < rightId ? -1 : 1
  }
}

/**
 * Order the Pinned section's rows, shared by the sidebar and the command palette so both read the
 * same order. `manual` is the user's own pin order and arrives unchanged.
 */
export function sortPinnedSessions(
  sessions: readonly SessionInfo[],
  ordering: PinnedSortKey,
  { locale, turns }: PinnedSortOptions = {}
): SessionInfo[] {
  if (ordering === 'manual') {
    return [...sessions]
  }

  if (ordering === 'name') {
    return [...sessions].sort(compareSessionTitles(locale))
  }

  return [...sessions].sort(byChatActivity(turns))
}
