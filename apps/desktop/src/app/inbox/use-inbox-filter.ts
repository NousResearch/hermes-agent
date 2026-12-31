import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Codecs, persistentAtom } from '@/lib/persisted'
import type { InboxRow } from '@/store/inbox'

/** The Inbox's All / Unread choice, remembered on this device. */
export const $inboxUnreadOnly = persistentAtom('hermes.desktop.inbox.unreadOnly', false, Codecs.bool)

/** The rows to list. Under Unread, a row that was listed stays once it is read, so nothing moves under the
 *  pointer; leaving the page forgets those, and so does losing the row (another machine or agent). */
export function useInboxFilter(items: InboxRow[]): InboxRow[] {
  const unreadOnly = useStore($inboxUnreadOnly)
  const [kept, setKept] = useState<ReadonlySet<string>>(() => new Set())
  const rows = items.filter(item => kept.has(item.key) || (unreadOnly && item.unread))
  const keys = new Set(rows.map(row => row.key))

  if (keys.size !== kept.size || rows.some(row => !kept.has(row.key))) {
    setKept(keys)
  }

  return unreadOnly ? rows : items
}
