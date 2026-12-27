import { useStore } from '@nanostores/react'
import { useCallback, useId } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'
import type { InboxItem } from '@/store/inbox'

import {
  $inboxSearch,
  $inboxSelected,
  $inboxUnreadOnly,
  filterInboxItems,
  inboxListScrollTop,
  rememberInboxListScroll
} from './inbox-layout'

interface InboxResultListProps {
  items: InboxItem[]
  now: number
  /** Opens a picked row right away (the Portal sidebar); the row becomes the selection only if it
   *  opened, so a refused open leaves the selection on the chat that stays open. */
  onPick?: (item: InboxItem) => boolean
}

/** The results as a narrow list with its own search, unread filter and scroll, which all outlive a
 *  remount. Used beside the classic layout's reading pane and as the Portal chat sidebar's body. */
export function InboxResultList({ items, now, onPick }: InboxResultListProps) {
  const { locale, t } = useI18n()
  const copy = t.inbox
  const selectedId = useStore($inboxSelected)
  const query = useStore($inboxSearch)
  const unreadOnly = useStore($inboxUnreadOnly)
  const shown = filterInboxItems(items, query, unreadOnly)
  // Each time the list mounts (the page came back, or a filter that emptied it cleared) it returns
  // to where the reader left it.
  const restoreScroll = useCallback((node: HTMLUListElement | null) => {
    if (node) {
      node.scrollTop = inboxListScrollTop()
    }
  }, [])

  return (
    <>
      <div className="flex items-center gap-1.5 px-2 pb-2">
        <input
          aria-label={copy.searchResults}
          className="h-7 min-w-0 flex-1 rounded-md border border-(--ui-stroke-tertiary) bg-transparent px-2 text-xs text-foreground placeholder:text-(--ui-text-tertiary) focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40"
          onChange={event => $inboxSearch.set(event.target.value)}
          placeholder={copy.searchPlaceholder}
          type="search"
          value={query}
        />
        <Button
          aria-pressed={unreadOnly}
          className="aria-pressed:bg-(--ui-control-active-background) aria-pressed:text-foreground"
          onClick={() => $inboxUnreadOnly.set(!unreadOnly)}
          size="sm"
          variant="ghost"
        >
          {copy.unreadOnly}
        </Button>
      </div>
      {shown.length === 0 ? (
        <div className="flex flex-col items-start gap-2 px-4 py-3">
          <p className="text-xs text-(--ui-text-tertiary)">
            {unreadOnly && !query.trim() ? copy.noUnread : copy.noMatches}
          </p>
          {query && (
            <Button onClick={() => $inboxSearch.set('')} size="sm" variant="outline">
              {copy.clearSearch}
            </Button>
          )}
        </div>
      ) : (
        <ul
          aria-label={copy.results}
          className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto px-2 pb-3 [scrollbar-gutter:stable]"
          onScroll={event => rememberInboxListScroll(event.currentTarget.scrollTop)}
          ref={restoreScroll}
        >
          {shown.map(item => (
            <li key={item.session_id}>
              <button
                aria-current={item.session_id === selectedId ? 'true' : undefined}
                className="inbox-sidebar-row"
                onClick={() => {
                  if (!onPick || onPick(item)) {
                    $inboxSelected.set(item.session_id)
                  }
                }}
                type="button"
              >
                <span
                  aria-label={item.unread ? copy.unread : undefined}
                  className={cn(
                    'mt-1.5 size-1.5 shrink-0 rounded-full',
                    item.unread ? 'bg-(--ui-success)' : 'bg-transparent'
                  )}
                  role={item.unread ? 'status' : undefined}
                />
                <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                  <span className="flex min-w-0 items-center gap-2">
                    <span
                      className={cn(
                        'min-w-0 truncate text-[0.8125rem]',
                        item.unread ? 'font-semibold text-foreground' : 'font-medium text-(--ui-text-secondary)'
                      )}
                    >
                      {item.job_name}
                    </span>
                    {item.running && (
                      <Badge size="xs" variant="warn">
                        {copy.running}
                      </Badge>
                    )}
                    <span className="ml-auto shrink-0 text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums">
                      {relativeTime(item.delivered_at * 1000, now, locale)}
                    </span>
                  </span>
                  <span className="truncate text-xs text-(--ui-text-tertiary)">{item.preview || copy.noPreview}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </>
  )
}

interface InboxSidebarProps {
  items: InboxItem[]
  now: number
  /** The page's one door into a result's real chat (resume, focus or load, then mark read). */
  onOpen: (item: InboxItem) => void
}

/** The classic shell's default sidebar layout: the same results as the table, as a narrow list beside a reading pane.
 *  Picking a row only reads its preview; the chat opens from the pane, through the same door as the
 *  table, so a running result still opens view-only. */
export function InboxSidebar({ items, now, onOpen }: InboxSidebarProps) {
  const { locale, t } = useI18n()
  const copy = t.inbox
  const selectedId = useStore($inboxSelected)
  const selected = items.find(item => item.session_id === selectedId) ?? null
  const headingId = useId()

  return (
    <div className="inbox-sidebar" data-inbox-layout="sidebar">
      <aside className="inbox-sidebar-list">
        <InboxResultList items={items} now={now} />
      </aside>
      {selected ? (
        <section aria-labelledby={headingId} className="inbox-sidebar-pane">
          <header className="flex min-w-0 items-center gap-2">
            <h2 className="min-w-0 truncate text-sm font-semibold text-foreground" id={headingId}>
              {selected.job_name}
            </h2>
            {selected.running && (
              <Badge size="xs" variant="warn">
                {copy.running}
              </Badge>
            )}
            <span className="ml-auto shrink-0 text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums">
              {relativeTime(selected.delivered_at * 1000, now, locale)}
            </span>
          </header>
          <p className="text-xs leading-relaxed whitespace-pre-wrap text-(--ui-text-secondary)">
            {selected.preview || copy.noPreview}
          </p>
          {selected.running && <p className="text-xs text-(--ui-text-tertiary)">{copy.runningNote}</p>}
          <div>
            <Button onClick={() => onOpen(selected)} size="sm" variant="outline">
              {selected.running ? copy.viewRun : copy.openChat}
            </Button>
          </div>
        </section>
      ) : (
        <div className="inbox-sidebar-pane inbox-sidebar-pane-empty">
          <p className="text-xs text-(--ui-text-tertiary)">{copy.selectPrompt}</p>
        </div>
      )}
    </div>
  )
}
