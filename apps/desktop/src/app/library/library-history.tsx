import './library-history.css'

import { Button } from '@/components/ui/button'

import { useLibraryHistoryCopy } from './library-history-copy'
import type { ItemHistoryView } from './use-item-index'

interface LibraryHistoryProps {
  /** When the Library was last checked; null before the first check finished. */
  checkedAt: null | number
  history: ItemHistoryView
  /** The Library is loading its first list. */
  loading: boolean
  /** Checks again everything looked through so far, the chats that could not be read included. */
  onRetry: () => void
}

function statusLine(history: ItemHistoryView, copy: ReturnType<typeof useLibraryHistoryCopy>): string {
  if (history.loading) {
    return history.progress ? copy.progress(history.progress.done, history.progress.total) : copy.listing
  }

  return history.more ? copy.covered(history.chats) : copy.coveredAll(history.chats)
}

/** The Library's foot: how many chats its items come from, one step further back at a time, and what could not
 *  be read. */
export function LibraryHistory({ checkedAt, history, loading, onRetry }: LibraryHistoryProps) {
  const copy = useLibraryHistoryCopy()

  if (checkedAt === null || loading) {
    return null
  }

  const problem = history.failed ? copy.listFailed : history.unread > 0 ? copy.unread(history.unread) : null

  return (
    <div className="library-history">
      <p role="status">{statusLine(history, copy)}</p>
      {problem && !history.loading && (
        <p className="library-history-problem" role="alert">
          {problem}
        </p>
      )}
      {problem && !history.loading && (
        <Button onClick={history.failed ? () => void history.loadOlder() : onRetry} size="sm" variant="secondary">
          {copy.retry}
        </Button>
      )}
      {history.more && !history.failed && (
        <Button disabled={history.loading} onClick={() => void history.loadOlder()} size="sm" variant="secondary">
          {copy.older}
        </Button>
      )}
    </div>
  )
}
