import type { InboxRow } from '@/store/inbox'

export interface InboxGroup {
  key: string
  /** One routine's results, newest first; never empty. */
  results: InboxRow[]
}

/** One group per routine (same machine, agent and job), in the order of each routine's newest result.
 *  `items` is newest first, as `$inboxItems` is. A result without a job id stays on its own. */
export function groupInboxResults(items: readonly InboxRow[]): InboxGroup[] {
  const groups = new Map<string, InboxGroup>()

  for (const item of items) {
    const key = item.job_id ? JSON.stringify(['job', item.connectionId, item.profile, item.job_id]) : item.key
    const group = groups.get(key)

    if (group) {
      group.results.push(item)
    } else {
      groups.set(key, { key, results: [item] })
    }
  }

  return [...groups.values()]
}

/** What a closed fold must still say about the results inside it. */
export function foldedCounts(results: readonly InboxRow[]): { failed: number; running: number; unread: number } {
  return {
    failed: results.filter(item => item.failed).length,
    running: results.filter(item => item.running).length,
    unread: results.filter(item => item.unread).length
  }
}
