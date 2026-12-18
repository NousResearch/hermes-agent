import { useStore } from '@nanostores/react'
import { useEffect, useMemo } from 'react'

import { requestComposerSubmit } from '@/app/chat/composer/focus'
import type { InteractiveDiffLines } from '@/components/chat/diff-lines'
import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { ReviewFindingSeverity } from '@/lib/review-findings'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import { $reviewFiles, $reviewScopeTarget, reviewCommentReader, selectReviewFile } from '@/store/review'
import {
  $reviewFindings,
  $reviewFindingSelected,
  latestFindingsReply,
  loadReviewFindings,
  prepareReviewFindingFix,
  type ReviewFinding,
  reviewFindingsFor,
  selectReviewFinding
} from '@/store/review-findings'
import { $messages } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { useReviewCommentLines } from './review-comments'

const SEVERITY_CLASS: Record<ReviewFindingSeverity, string> = {
  critical: 'border-(--ui-status-error) text-(--ui-status-error)',
  info: 'border-(--ui-stroke-secondary) text-(--ui-text-tertiary)',
  major: 'border-(--ui-status-warning) text-(--ui-status-warning)',
  minor: 'border-(--ui-stroke-secondary) text-(--ui-text-secondary)'
}

function rowKeys(finding: ReviewFinding): string[] {
  if (!finding.anchor || finding.stale) {
    return []
  }

  const keys: string[] = []

  for (let n = finding.anchor.line; n <= finding.anchor.endLine; n += 1) {
    keys.push(`${finding.anchor.side}:${n}`)
  }

  return keys
}

/** The findings of the review on screen (none when they belong to another
 *  chat, repo, checkout or scope). */
function useOwnFindings(): ReviewFinding[] {
  const set = useStore($reviewFindings)

  useStore($reviewScopeTarget)
  useStore($reviewFiles)

  return reviewFindingsFor(set, reviewCommentReader().owner())
}

/** Diff-row overlay for the selected file: rows named by a finding are
 *  tinted, the opened finding's rows are outlined and scrolled to. */
export function useReviewFindingLines(selectedPath: null | string): Partial<InteractiveDiffLines> {
  const findings = useOwnFindings()
  const selected = useStore($reviewFindingSelected)

  return useMemo(() => {
    const onFile = findings.filter(finding => finding.path === selectedPath)
    const open = onFile.find(finding => finding.id === selected)
    const focused = open ? rowKeys(open) : []

    return {
      flagged: new Set(onFile.flatMap(rowKeys)),
      focusedKeys: new Set(focused),
      revealKey: focused[0] ?? null
    }
  }, [findings, selected, selectedPath])
}

/** The selected file's diff rows with line comments and findings together. */
export function useReviewDiffLines(selectedPath: null | string): InteractiveDiffLines | undefined {
  const commentLines = useReviewCommentLines(selectedPath)
  const findingLines = useReviewFindingLines(selectedPath)

  return useMemo(() => commentLines && { ...commentLines, ...findingLines }, [commentLines, findingLines])
}

/** Reviewer findings from the owning chat's latest `review-findings` reply:
 *  located ones beside their changed lines, unlocated ones listed on their
 *  own. Opening the pane or a finding is read-only; only "Fix selected
 *  finding" sends anything, and only the one finding the user picked. */
export function ReviewFindings() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const target = useStore($reviewScopeTarget)
  const mainMessages = useStore($messages)
  const states = useStore($sessionStates)
  const files = useStore($reviewFiles)
  const set = useStore($reviewFindings)
  const selected = useStore($reviewFindingSelected)
  const findings = useOwnFindings()

  const reply = useMemo(() => latestFindingsReply(target, mainMessages, states), [mainMessages, states, target])
  const owner = JSON.stringify(reviewCommentReader().owner())
  const filesKey = files.map(file => file.path).join('\n')

  useEffect(() => {
    void loadReviewFindings(reviewCommentReader(), reply)
    // Re-locate when the reply, the review's owner or its file list changes.
  }, [reply?.id, reply?.text, owner, filesKey]) // eslint-disable-line react-hooks/exhaustive-deps

  if (findings.length === 0) {
    return null
  }

  const severity: Record<ReviewFindingSeverity, string> = {
    critical: c.findingSeverityCritical,
    info: c.findingSeverityInfo,
    major: c.findingSeverityMajor,
    minor: c.findingSeverityMinor
  }

  const located = findings.filter(finding => finding.anchor)
  const unlocated = findings.filter(finding => !finding.anchor)

  const open = (finding: ReviewFinding) => {
    selectReviewFinding(finding.id)
    const file = finding.anchor && $reviewFiles.get().find(item => item.path === finding.path)

    if (file && $reviewFindingSelected.get() === finding.id) {
      void selectReviewFile(file)
    }
  }

  const fixSelected = async () => {
    const fix = await prepareReviewFindingFix(reviewCommentReader())

    if (!fix) {
      return
    }

    if ('unreadable' in fix) {
      notifyError(new Error(c.commentsNotRechecked(fix.unreadable)), c.fixSelectedFinding)

      return
    }

    if (!requestComposerSubmit(fix.prompt, { target: fix.target })) {
      notifyError(new Error(c.agentShipUnavailable), c.fixSelectedFinding)
    }
  }

  const item = (finding: ReviewFinding) => {
    const isOpen = finding.id === selected
    const where = finding.anchor
      ? `${finding.path}:${finding.anchor.line}${finding.anchor.endLine !== finding.anchor.line ? `-${finding.anchor.endLine}` : ''}`
      : finding.path

    return (
      <button
        aria-pressed={isOpen}
        className={cn(
          'flex w-full flex-col items-start gap-0.5 rounded-md px-1.5 py-1 text-left hover:bg-(--ui-control-hover-background)',
          isOpen ? 'bg-(--ui-control-hover-background) ring-1 ring-(--ui-status-warning)' : 'bg-(--ui-control-background)'
        )}
        data-review-finding-item={finding.anchor ? 'located' : 'unlocated'}
        key={finding.id}
        onClick={() => open(finding)}
        type="button"
      >
        <span className="flex w-full min-w-0 items-center gap-1">
          <span
            className={cn(
              'shrink-0 rounded-sm border px-1 text-[0.58rem] leading-3.5',
              SEVERITY_CLASS[finding.severity]
            )}
          >
            {severity[finding.severity]}
          </span>
          <span className="min-w-0 flex-1 truncate text-[0.68rem] text-(--ui-text-secondary)">{finding.title}</span>
          {finding.stale && (
            <span className="shrink-0 text-[0.58rem] text-(--ui-status-warning)">{c.commentOutdated}</span>
          )}
        </span>
        {where && <span className="truncate font-mono text-[0.6rem] text-(--ui-text-tertiary)">{where}</span>}
        {isOpen && finding.explanation && (
          <span className="text-[0.66rem] wrap-break-word whitespace-pre-wrap text-(--ui-text-secondary)">
            {finding.explanation}
          </span>
        )}
      </button>
    )
  }

  return (
    <div
      className="flex min-h-0 shrink flex-col gap-1 overflow-y-auto border-t border-(--ui-stroke-secondary) p-2"
      data-review-findings=""
      data-suppress-pane-reveal-side=""
    >
      <div className="flex items-center gap-1">
        <Tip label={c.reviewFindingsReadOnly}>
          <span className="min-w-0 flex-1 text-[0.66rem] font-medium text-(--ui-text-secondary)">
            {c.reviewFindings(findings.length)}
          </span>
        </Tip>
        <Button
          className="min-w-0 shrink-0 text-[0.7rem]"
          data-review-finding-fix=""
          disabled={!findings.some(finding => finding.id === selected)}
          onClick={() => void fixSelected()}
          size="sm"
          variant="outline"
        >
          {c.fixSelectedFinding}
        </Button>
      </div>
      <div className="flex max-h-56 flex-col gap-1 overflow-auto">
        {located.map(item)}
        {unlocated.length > 0 && (
          <div className="pt-1 text-[0.62rem] font-medium text-(--ui-text-tertiary)">{c.reviewFindingsUnlocated}</div>
        )}
        {unlocated.map(item)}
        {set && set.rejected > 0 && (
          <div className="text-[0.6rem] text-(--ui-text-tertiary)">{c.reviewFindingsRejected(set.rejected)}</div>
        )}
      </div>
    </div>
  )
}
