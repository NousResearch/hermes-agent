import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useId, useLayoutEffect, useRef } from 'react'

import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { type Locale, useI18n } from '@/i18n'
import { relativeTime } from '@/lib/time'
import type { InboxRow } from '@/store/inbox'

import { CatalogMoreButton } from '../capabilities/catalog/catalog-more-button'

import { foldedCounts, type InboxGroup } from './inbox-groups'
import { InboxRowCard, type InboxRowCardProps } from './inbox-row'
import { $inboxUnreadOnly } from './use-inbox-filter'

/** Older results shown when a fold opens, and how many more each "Show more" adds. */
const FOLD_PAGE = 20

/** Open folds by group key, for as long as the window lives. The value is the delivery time of the oldest
 *  result shown (0: all of them), so a new result arriving on top never pushes a shown one out. */
const $openFolds = atom<Readonly<Record<string, number>>>({})

// A result newer than the page's clock arrived just now, not "in 13 sec.".
const ageOf = (item: InboxRow, now: number, locale: Locale) =>
  relativeTime(Math.min(item.delivered_at * 1000, now), now, locale)

interface FoldedRowProps extends Omit<InboxRowCardProps, 'age' | 'item'> {
  /** The page's minute clock (ms). Each row gets its age in words, so a tick redraws only the rows it changes. */
  now: number
}

interface InboxGroupCardProps extends FoldedRowProps {
  group: InboxGroup
}

/** A routine's newest result, with its older ones folded below it. */
export function InboxGroupCard({ group, now, ...row }: InboxGroupCardProps) {
  const { locale } = useI18n()
  const [newest, ...older] = group.results

  // The newest row is not keyed: when a newer result takes its place, focus stays on the routine's card.
  return (
    <>
      <div data-inbox-key={newest.key}>
        <InboxRowCard {...row} age={ageOf(newest, now, locale)} item={newest} />
      </div>
      {older.length > 0 && (
        <OlderResults {...row} foldKey={group.key} jobName={newest.job_name} now={now} older={older} />
      )}
    </>
  )
}

interface OlderResultsProps extends FoldedRowProps {
  foldKey: string
  jobName: string
  older: InboxGroup['results']
}

function OlderResults({ foldKey, jobName, now, older, ...row }: OlderResultsProps) {
  const { locale, t } = useI18n()
  const copy = t.inbox
  const listId = useId()
  const listRef = useRef<HTMLUListElement>(null)
  const focusRow = useRef<null | number>(null)
  const { [foldKey]: oldestShown, ...otherFolds } = useStore($openFolds)
  const open = oldestShown !== undefined
  // At least a first page: Unread or an archive can leave nothing that new, and an open fold is never empty.
  const shown = open ? older.filter((item, index) => index < FOLD_PAGE || item.delivered_at >= oldestShown) : []
  const { failed, running, unread } = foldedCounts(older)
  // Under Unread "9 earlier results" are 9 unread ones: say it once.
  const allUnread = useStore($inboxUnreadOnly) && unread === older.length

  const show = (count: number) =>
    $openFolds.set({ ...otherFolds, [foldKey]: count < older.length ? older[count - 1].delivered_at : 0 })

  const showMore = () => {
    // The last step removes the button: hand its focus to the first result it revealed.
    if (shown.length + FOLD_PAGE >= older.length) {
      focusRow.current = shown.length
    }

    show(shown.length + FOLD_PAGE)
  }

  useLayoutEffect(() => {
    if (focusRow.current !== null) {
      listRef.current?.children[focusRow.current]?.querySelector('button')?.focus()
      focusRow.current = null
    }
  }, [oldestShown])

  // `relative` holds the screen-reader text inside the scroller; without it the page frame scrolls too.
  return (
    <>
      <button
        aria-controls={open ? listId : undefined}
        aria-expanded={open}
        className="inbox-fold-toggle relative flex w-full items-center gap-1.5 rounded-(--portal-radius-settings-card,var(--radius-xl)) py-1.5 pr-4 pl-3.5 text-left text-xs text-(--ui-text-tertiary) hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40"
        onClick={() => (open ? $openFolds.set(otherFolds) : show(FOLD_PAGE))}
        type="button"
      >
        <DisclosureCaret open={open} />
        <span className="min-w-0">
          <span className="sr-only">{jobName}: </span>
          {copy.earlierResults(older.length)}
          {unread > 0 && !allUnread && (
            <>
              {' · '}
              <span className="font-medium text-foreground">{copy.unreadCount(unread)}</span>
            </>
          )}
          {failed > 0 && (
            <>
              {' · '}
              <span className="font-medium text-destructive">{copy.failedCount(failed)}</span>
            </>
          )}
          {running > 0 && ` · ${copy.runningCount(running)}`}
        </span>
      </button>
      {open && (
        // Lighter than the card above: the same rows, without the card fill.
        <div className="inbox-fold ml-4 border-l border-(--ui-stroke-tertiary) [--ui-bg-card:transparent]">
          <ul className="flex flex-col" id={listId} ref={listRef}>
            {shown.map(item => (
              <li data-inbox-key={item.key} key={item.key}>
                <InboxRowCard {...row} age={ageOf(item, now, locale)} compact item={item} />
              </li>
            ))}
          </ul>
          {shown.length < older.length && <CatalogMoreButton className="my-2 ml-4" onMore={showMore} />}
        </div>
      )}
    </>
  )
}
