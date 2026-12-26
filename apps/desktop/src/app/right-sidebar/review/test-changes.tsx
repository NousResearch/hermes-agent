import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { TestSignal } from '@/lib/review-test-signals'
import { cn } from '@/lib/utils'
import {
  $reviewTestChanges,
  $reviewTestSignals,
  $reviewTestsOnly,
  MAX_SCANNED_TEST_FILES,
  toggleReviewTestsOnly
} from '@/store/review-tests'

// Changed-test review: a header filter, a one-line summary under the scope row,
// a per-file flag in the tree and the flag's reasons above the selected diff.
// Every flag reads as "look here", in a neutral tone, never as a failed check.

function useSignalLabels(): (signals: TestSignal[]) => string[] {
  const { t } = useI18n()
  const labels = t.statusStack.coding.testSignals

  return signals =>
    signals.map(({ count, kind }) => (kind === 'fileDeleted' ? labels.fileDeleted : labels[kind](count)))
}

/** Header toggle narrowing the tree to test files. */
export function ReviewTestsToggle({ className }: { className?: string }) {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const testsOnly = useStore($reviewTestsOnly)
  const changes = useStore($reviewTestChanges)
  const label = testsOnly ? c.showAllChanges : c.testsOnly

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        aria-pressed={testsOnly}
        className={cn(className, testsOnly && 'bg-(--ui-row-active-background) text-foreground')}
        disabled={changes.length === 0 && !testsOnly}
        onClick={toggleReviewTestsOnly}
        size="icon-xs"
        variant="ghost"
      >
        <Codicon name="beaker" size="0.8125rem" />
      </Button>
    </Tip>
  )
}

/** "2 test files changed · 1 to check" under the scope row; absent when no test file changed. */
export function ReviewTestsSummary() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const changes = useStore($reviewTestChanges)
  const scanned = useStore($reviewTestSignals)
  const testsOnly = useStore($reviewTestsOnly)

  if (changes.length === 0) {
    return null
  }

  const flagged = changes.filter(change => change.signals.length > 0).length
  const unscanned = changes.length > MAX_SCANNED_TEST_FILES ? changes.filter(change => !(change.file.path in scanned)).length : 0

  return (
    <button
      aria-pressed={testsOnly}
      className="mx-2 mb-1.5 flex min-w-0 items-center gap-1.5 rounded-md px-1.5 py-1 text-left text-[0.7rem] text-(--ui-text-tertiary) hover:bg-(--ui-row-hover-background) hover:text-(--ui-text-secondary)"
      data-slot="review-tests-summary"
      data-suppress-pane-reveal-side=""
      onClick={toggleReviewTestsOnly}
      title={c.testsHeuristic}
      type="button"
    >
      <Codicon aria-hidden className="shrink-0" name="beaker" size="0.75rem" />
      <span className="min-w-0 truncate">
        {c.testsChanged(changes.length)}
        {flagged > 0 && <span className="text-amber-500/85"> · {c.testsToCheck(flagged)}</span>}
        {unscanned > 0 && <span> · {c.testsUnscanned(unscanned)}</span>}
      </span>
    </button>
  )
}

/** Tree-row flag for a test file with something to look at. */
export function ReviewTestFlag({ path }: { path: string }) {
  const signals = useStore($reviewTestSignals)[path]
  const labels = useSignalLabels()

  if (!signals?.length) {
    return null
  }

  const text = labels(signals).join(' · ')

  return (
    <span
      aria-label={text}
      className="flex shrink-0 text-amber-500/85"
      data-slot="review-test-flag"
      role="img"
      title={text}
    >
      <Codicon name="eye" size="0.75rem" />
    </span>
  )
}

/** The selected test file's flags above its raw diff, labelled as heuristics. */
export function ReviewSelectedTestSignals({ path }: { path: string }) {
  const { t } = useI18n()
  const signals = useStore($reviewTestSignals)[path]
  const labels = useSignalLabels()

  if (!signals?.length) {
    return null
  }

  return (
    <div
      className="flex min-w-0 flex-col gap-0.5 px-2.5 pb-1.5 text-[0.66rem]"
      data-slot="review-test-signals"
      data-suppress-pane-reveal-side=""
    >
      <span className="flex min-w-0 items-center gap-1 text-amber-500/85">
        <Codicon aria-hidden className="shrink-0" name="eye" size="0.7rem" />
        <span className="min-w-0 truncate">{labels(signals).join(' · ')}</span>
      </span>
      <span className="text-(--ui-text-tertiary)">{t.statusStack.coding.testsHeuristic}</span>
    </div>
  )
}
