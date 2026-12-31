import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useState, useSyncExternalStore } from 'react'

import { Codecs, persistentAtom } from '@/lib/persisted'
import { $inboxAnswers, $inboxMarkingAll, type InboxRow } from '@/store/inbox'

/** The Inbox's All / Unread choice, remembered on this device. */
export const $inboxUnreadOnly = persistentAtom('hermes.desktop.inbox.unreadOnly', false, Codecs.bool)

/** Whether every visible agent has answered. Until then, no unread row is not the same as nothing unread. */
export const $inboxCoverage = computed($inboxAnswers, answers => {
  const latest = [...answers.values()]

  return latest.includes('failed') ? 'failed' : latest.includes(null) ? 'pending' : 'complete'
})

/** Agents that answered since this component mounted. Joined, so later answers do not redraw the page. */
function useAnsweredThisVisit(): string[] {
  const [before] = useState(() => $inboxAnswers.get())

  const answered = useSyncExternalStore($inboxAnswers.listen, () =>
    [...$inboxAnswers.get()]
      .filter(([profile, answer]) => typeof answer === 'number' && answer !== before.get(profile))
      .map(([profile]) => profile)
      .join('\n')
  )

  return answered.split('\n')
}

/** The rows to list. Under Unread, a row its agent reported unread during this visit stays once it is read,
 *  so nothing moves under the pointer; a row still shown from before the visit goes if it turns out read.
 *  Leaving the page forgets the kept rows, and so do Mark all as read and losing the row (another machine or
 *  agent). */
export function useInboxFilter(items: InboxRow[]): InboxRow[] {
  const unreadOnly = useStore($inboxUnreadOnly)
  const answered = useAnsweredThisVisit()
  const [kept, setKept] = useState<ReadonlySet<string>>(() => new Set())
  const clearing = useStore($inboxMarkingAll)
  const rows = items.filter(item => (kept.has(item.key) && !clearing) || (unreadOnly && item.unread))
  const keys = rows.filter(row => kept.has(row.key) || answered.includes(row.profile)).map(row => row.key)

  if (keys.length !== kept.size || keys.some(key => !kept.has(key))) {
    setKept(new Set(keys))
  }

  return unreadOnly ? rows : items
}
