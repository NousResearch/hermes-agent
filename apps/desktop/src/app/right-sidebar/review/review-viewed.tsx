import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import {
  $reviewFiles,
  $reviewViewedPaths,
  nextUnviewedReviewFile,
  selectReviewFile,
  toggleReviewViewed
} from '@/store/review'
import { $reviewRevisions, $reviewViewedRenames } from '@/store/review-viewed'

const ACTION_BTN = 'size-5 rounded-md text-(--ui-text-tertiary) hover:text-foreground'

/** "Viewed" checkbox in the selected file's diff header. Marks the revision on
 *  screen; disabled until that diff has loaded. */
export function ReviewViewedToggle({ path }: { path: string }) {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const viewed = useStore($reviewViewedPaths).has(path)
  const known = Boolean(useStore($reviewRevisions)[path])
  const label = viewed ? c.markUnviewed : c.markViewed

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        aria-pressed={viewed}
        className={cn(ACTION_BTN, viewed && 'text-(--ui-accent) hover:text-(--ui-accent)')}
        data-review-viewed-toggle=""
        disabled={!known}
        onClick={() => toggleReviewViewed(path)}
        size="icon-xs"
        variant="ghost"
      >
        <Codicon name={viewed ? 'pass-filled' : 'circle-large-outline'} size="0.8rem" />
      </Button>
    </Tip>
  )
}

/** "N of M viewed" with a jump to the next unread file. Hidden until a file
 *  has been marked, so the pane is unchanged for reviewers who never mark. */
export function ReviewViewedProgress() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const files = useStore($reviewFiles)
  const viewed = useStore($reviewViewedPaths)
  const renames = useStore($reviewViewedRenames)

  if (files.length === 0 || (viewed.size === 0 && Object.keys(renames).length === 0)) {
    return null
  }

  const remaining = files.length - viewed.size

  return (
    <div
      className="flex shrink-0 items-center gap-1 px-2.5 pb-1 text-[0.64rem] text-(--ui-text-tertiary)"
      data-review-viewed-progress=""
      data-suppress-pane-reveal-side=""
    >
      <span className="min-w-0 flex-1 truncate">{c.viewedCount(viewed.size, files.length)}</span>
      {remaining > 0 && (
        <Button
          className="h-5 px-1.5 text-[0.64rem] text-(--ui-text-secondary) hover:text-foreground"
          onClick={() => {
            const next = nextUnviewedReviewFile()

            if (next) {
              void selectReviewFile(next)
            }
          }}
          size="sm"
          variant="ghost"
        >
          {c.nextUnviewed}
          <Codicon name="arrow-down" size="0.7rem" />
        </Button>
      )}
    </div>
  )
}

/** Row marker in the changed-file list: read at this revision, or content
 *  identical to a file read under another path (not carried over). */
export function ReviewViewedBadge({ path }: { path: string }) {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const viewed = useStore($reviewViewedPaths).has(path)
  const renamedFrom = useStore($reviewViewedRenames)[path]

  if (renamedFrom) {
    return (
      <Tip label={c.viewedRenamedHint(renamedFrom)}>
        <span className="shrink-0 text-(--ui-status-warning)" data-review-viewed-renamed="">
          <Codicon name="warning" size="0.7rem" />
        </span>
      </Tip>
    )
  }

  return viewed ? (
    <span aria-label={c.viewed} className="shrink-0 text-(--ui-accent)" data-review-viewed-row="" role="img">
      <Codicon name="pass-filled" size="0.7rem" />
    </span>
  ) : null
}
