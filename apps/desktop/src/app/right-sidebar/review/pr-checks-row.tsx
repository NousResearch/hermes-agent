import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { PrChecksCopy } from '@/i18n/types_pr_checks'
import { type PrChecksState, type PrChecksSummary, summarizePrChecks } from '@/lib/pr-checks'
import { cn } from '@/lib/utils'
import { $reviewShipInfo, $reviewShipInfoLoading, refreshShipChecks } from '@/store/review'

const ICON = '0.85rem'
const FAILED_SHOWN = 3

interface StateLook {
  icon: string
  tone: string
  spinning?: boolean
  text: (copy: PrChecksCopy, summary: PrChecksSummary) => string
}

// One row per state: glyph, colour and sentence. Only `passing` is ever green, and it is only
// reached from a fresh rollup for the commit the checkout is on (see summarizePrChecks).
const LOOK: Record<PrChecksState, StateLook> = {
  failing: { icon: 'error', text: (c, s) => c.failing(s.failed.length, s.total), tone: 'text-(--ui-red)' },
  none: { icon: 'circle-slash', text: c => c.none, tone: 'text-(--ui-text-tertiary)' },
  outdated: { icon: 'history', text: (c, s) => c.outdated(s.headShort), tone: 'text-(--ui-text-tertiary)' },
  incomplete: { icon: 'question', text: c => c.incomplete, tone: 'text-(--ui-text-tertiary)' },
  skipped: { icon: 'circle-slash', text: (c, s) => c.counts(0, s.total), tone: 'text-(--ui-text-tertiary)' },
  passing: {
    icon: 'pass',
    text: (c, s) => s.passed === s.total ? c.passing(s.total) : c.counts(s.passed, s.total - s.passed),
    tone: 'text-(--ui-green)'
  },
  pending: {
    icon: 'loading',
    spinning: true,
    text: (c, s) => c.pending(s.pending, s.total),
    tone: 'text-(--ui-yellow)'
  },
  unknown: { icon: 'question', text: c => c.unknown, tone: 'text-(--ui-text-tertiary)' }
}

const openExternal = (url: string) => void window.hermesDesktop?.openExternal?.(url)

/** The branch PR's CI checks, shown whenever the branch has a PR — independent of whether the
 *  working tree has changes, so a clean, pushed branch still shows pending → failing checks. */
export function PrChecksRow() {
  const { t } = useI18n()
  const c = t.prChecks
  const ship = useStore($reviewShipInfo)
  const loading = useStore($reviewShipInfoLoading)
  const summary = summarizePrChecks(ship)

  if (!ship.pr || !summary) {
    return null
  }

  const look = LOOK[summary.state]
  const pr = ship.pr
  const extraFailed = summary.failed.length - FAILED_SHOWN

  return (
    <div
      className="flex shrink-0 flex-col gap-0.5 px-2 pt-1.5 text-[0.68rem]"
      data-checks-state={summary.state}
      data-slot="review-pr-checks"
      data-suppress-pane-reveal-side=""
    >
      <div className="flex min-w-0 items-center gap-1.5">
        <Codicon className={cn('shrink-0', look.tone)} name={look.icon} size={ICON} spinning={look.spinning} />
        {/* Wraps rather than truncates: the unknown / outdated sentences are the whole point
            of those states, and the pane is narrow. */}
        <span
          className="min-w-0 flex-1 leading-snug [overflow-wrap:anywhere] text-(--ui-text-secondary)"
          data-slot="review-pr-checks-summary"
        >
          {look.text(c, summary)}
        </span>
        <button
          aria-label={c.pr(pr.number)}
          className="shrink-0 text-(--ui-text-tertiary) underline-offset-2 hover:text-foreground hover:underline"
          onClick={() => openExternal(pr.url)}
          type="button"
        >
          #{pr.number}
        </button>
        <Tip label={c.refresh}>
          <Button
            aria-label={c.refresh}
            className="size-6 shrink-0 text-muted-foreground/80 hover:text-foreground"
            disabled={loading}
            onClick={refreshShipChecks}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="refresh" size={ICON} spinning={loading} />
          </Button>
        </Tip>
      </div>
      {summary.state === 'failing' && (
        <ul className="flex min-w-0 flex-col gap-0.5 pl-5" data-slot="review-pr-checks-failed">
          {summary.failed.slice(0, FAILED_SHOWN).map(check => (
            <li className="min-w-0" key={`${check.name}:${check.url}`}>
              {check.url ? (
                <button
                  aria-label={c.openLog(check.name)}
                  className="flex max-w-full min-w-0 items-center gap-1 text-(--ui-red) hover:underline"
                  onClick={() => openExternal(check.url)}
                  type="button"
                >
                  <span className="truncate">{check.name}</span>
                  <Codicon className="shrink-0" name="link-external" size="0.7rem" />
                </button>
              ) : (
                <span className="truncate text-(--ui-red)">{check.name}</span>
              )}
            </li>
          ))}
          {extraFailed > 0 && <li className="text-(--ui-text-tertiary)">{c.moreFailed(extraFailed)}</li>}
        </ul>
      )}
    </div>
  )
}
