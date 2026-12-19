import { useStore } from '@nanostores/react'

import { Codicon } from '@/components/ui/codicon'
import { DiffCount } from '@/components/ui/diff-count'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $reviewScope, $reviewScopeCwd, $reviewScopeTarget, revealReview } from '@/store/review'
import { $reviewTurnRoots, type ReviewTurnRoot } from '@/store/review-turn-roots'
import { $currentCwd } from '@/store/session'

/** Last turn in a project with several attached folders: one row per folder with its own totals
 *  and changed files. Picking a row moves the pane (and every stage/revert/commit) to that folder
 *  only; a folder that cannot be read says so while the others keep their diffs. */
export function ReviewTurnRoots() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const scope = useStore($reviewScope)
  const roots = useStore($reviewTurnRoots)
  const scopeCwd = useStore($reviewScopeCwd)
  const currentCwd = useStore($currentCwd)
  const target = useStore($reviewScopeTarget)
  const active = (scopeCwd || currentCwd || '').trim()

  if (scope !== 'lastTurn' || roots.length < 2) {
    return null
  }

  return (
    <div
      aria-label={c.turnRootsLabel}
      className="flex shrink-0 flex-col gap-0.5 px-2 pb-1.5"
      data-slot="review-turn-roots"
      data-suppress-pane-reveal-side=""
      role="group"
    >
      <div className="px-1 text-[0.64rem] text-(--ui-text-tertiary)">{c.turnRootsLabel}</div>
      {roots.map(root => (
        <TurnRootRow
          active={root.root === active}
          key={root.root}
          onSelect={() => revealReview(root.root, target)}
          root={root}
        />
      ))}
    </div>
  )
}

function TurnRootRow({ active, onSelect, root }: { active: boolean; onSelect: () => void; root: ReviewTurnRoot }) {
  const { t } = useI18n()
  const c = t.statusStack.coding

  const detail =
    root.status === 'unavailable'
      ? c.turnRootUnavailable
      : root.status === 'noBaseline'
        ? c.turnRootNoBaseline
        : root.files.length
          ? root.files.map(file => file.path).join(', ')
          : c.noChanges

  return (
    <button
      aria-current={active || undefined}
      aria-label={c.turnRootReview(root.label)}
      className={cn(
        'flex min-w-0 flex-col rounded px-1.5 py-1 text-left hover:bg-(--ui-control-hover-background)',
        active && 'bg-(--ui-control-active-background)'
      )}
      data-root-status={root.status}
      onClick={onSelect}
      type="button"
    >
      <span className="flex min-w-0 items-center gap-1.5 text-[0.7rem] text-(--ui-text-secondary)">
        <Codicon aria-hidden name={root.status === 'unavailable' ? 'warning' : 'repo'} size="0.75rem" />
        <span className="min-w-0 flex-1 truncate" title={root.root}>
          {root.label}
        </span>
        {root.status === 'ok' && <DiffCount added={root.added} className="text-[0.64rem]" removed={root.removed} />}
      </span>
      <span className="truncate pl-5 font-mono text-[0.62rem] text-(--ui-text-tertiary)" title={detail}>
        {detail}
      </span>
    </button>
  )
}
