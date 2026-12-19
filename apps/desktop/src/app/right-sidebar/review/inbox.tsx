import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { TabDropdown } from '@/components/ui/tab-dropdown'
import { Tip } from '@/components/ui/tooltip'
import type { HermesReviewInboxItem, HermesReviewResponsibility } from '@/global'
import { useI18n } from '@/i18n'
import type { ReviewInboxCopy } from '@/i18n/types_review_inbox'
import { cn } from '@/lib/utils'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $reviewScopeCwd } from '@/store/review'
import {
  $reviewInbox,
  $reviewInboxFilter,
  $reviewInboxPins,
  filterReviewInbox,
  refreshReviewInbox,
  REVIEW_INBOX_FILTERS,
  type ReviewInboxFilter,
  reviewInboxPinKey,
  toggleReviewInboxPin
} from '@/store/review-inbox'
import { $currentCwd } from '@/store/session'

const FILTER_LABEL: Record<ReviewInboxFilter, keyof ReviewInboxCopy> = {
  all: 'filterAll',
  assigned: 'filterAssigned',
  authored: 'filterAuthored',
  personal: 'filterPersonal',
  pinned: 'filterPinned',
  team: 'filterTeam'
}

/** Open pull requests in the pane's repository, sorted by why they are yours.
 *  A PR with several reasons is one row carrying every reason. */
export function ReviewInbox() {
  const { t } = useI18n()
  const c = t.statusStack.coding.reviewInbox
  const inbox = useStore($reviewInbox)
  const filter = useStore($reviewInboxFilter)
  const pins = useStore($reviewInboxPins)
  const scopeCwd = useStore($reviewScopeCwd)
  const currentCwd = useStore($currentCwd)
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)

  useEffect(() => {
    void refreshReviewInbox()
  }, [scopeCwd, currentCwd, connectionId, profile])

  const rows = filterReviewInbox(inbox.items, filter, pins)

  return (
    <section
      aria-label={c.title}
      className="flex max-h-[40%] min-h-0 shrink-0 flex-col border-b border-(--ui-stroke-secondary) pb-1"
      data-slot="review-inbox"
      data-suppress-pane-reveal-side=""
    >
      <div className="flex items-center gap-1 px-2.5 py-1">
        <span className="min-w-0 flex-1 truncate text-[0.68rem] font-medium text-(--ui-text-secondary)">
          {c.title}
          {inbox.repo && <span className="ml-1 font-normal text-(--ui-text-tertiary)">{inbox.repo}</span>}
        </span>
        <TabDropdown
          align="end"
          items={REVIEW_INBOX_FILTERS.map(id => ({
            active: id === filter,
            id,
            label: c[FILTER_LABEL[id]],
            onSelect: () => $reviewInboxFilter.set(id)
          }))}
        />
        <Tip label={c.refresh}>
          <Button
            aria-label={c.refresh}
            className="size-5"
            onClick={() => void refreshReviewInbox()}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="refresh" size="0.75rem" spinning={inbox.loading} />
          </Button>
        </Tip>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-1" role="list">
        {!inbox.ghReady ? (
          inbox.loading ? null : (
            <div className="px-2 py-1.5 text-[0.66rem] text-(--ui-text-tertiary)">{c.unavailable}</div>
          )
        ) : rows.length === 0 ? (
          <div className="px-2 py-1.5 text-[0.66rem] text-(--ui-text-tertiary)">{c.empty}</div>
        ) : (
          rows.map(item => (
            <InboxRow copy={c} item={item} key={reviewInboxPinKey(item)} pinned={pins.has(reviewInboxPinKey(item))} />
          ))
        )}
      </div>
    </section>
  )
}

const REASON_LABEL: Record<HermesReviewResponsibility, keyof ReviewInboxCopy> = {
  assigned: 'filterAssigned',
  authored: 'filterAuthored',
  personal: 'filterPersonal',
  team: 'filterTeam'
}

function InboxRow({ copy, item, pinned }: { copy: ReviewInboxCopy; item: HermesReviewInboxItem; pinned: boolean }) {
  return (
    <div
      className="group flex min-w-0 items-center gap-1.5 rounded px-1.5 py-1 hover:bg-(--ui-surface-hover)"
      data-pr={reviewInboxPinKey(item)}
      data-reasons={item.reasons.join(' ')}
      role="listitem"
    >
      <button
        className="flex min-w-0 flex-1 flex-col items-start text-left"
        onClick={() => void window.hermesDesktop?.openExternal?.(item.url)}
        title={item.url}
        type="button"
      >
        <span className="w-full truncate text-[0.7rem] text-(--ui-text-primary)">
          <span className="text-(--ui-text-tertiary)">#{item.number}</span> {item.title}
        </span>
        <span className="flex flex-wrap gap-1 pt-0.5">
          {item.reasons.map(reason => (
            <span
              className="rounded-sm bg-(--ui-surface-secondary) px-1 text-[0.6rem] text-(--ui-text-secondary)"
              key={reason}
            >
              {copy[REASON_LABEL[reason]]}
            </span>
          ))}
          {item.draft && <span className="px-1 text-[0.6rem] text-(--ui-text-tertiary)">{copy.draft}</span>}
        </span>
      </button>
      <Tip label={pinned ? copy.unpin : copy.pin}>
        <Button
          aria-label={pinned ? copy.unpin : copy.pin}
          aria-pressed={pinned}
          className={cn('size-5', !pinned && 'opacity-0 group-hover:opacity-100 focus-visible:opacity-100')}
          onClick={() => toggleReviewInboxPin(item)}
          size="icon-xs"
          variant="ghost"
        >
          <Codicon name={pinned ? 'pinned' : 'pin'} size="0.75rem" />
        </Button>
      </Tip>
    </div>
  )
}
