import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $reviewVisualProof, type VisualProofReceipt } from '@/store/review-visual-proof'

const OUTCOME_TONE: Record<VisualProofReceipt['outcome'], string> = {
  changed: 'text-amber-600 dark:text-amber-400',
  inconclusive: 'text-(--ui-text-tertiary)',
  match: 'text-emerald-600 dark:text-emerald-400'
}

/** Visual comparison proof attached to the checkout Review shows (`hermes visual-proof attach`).
 *  Hidden until proof exists. Each receipt says whether the capture matched its approved
 *  baseline, changed or could not be judged, draws the changed regions and masks on the capture's
 *  viewport, and turns into "out of date" once a commit or file edit follows the capture. */
export function ReviewVisualProof() {
  const { t } = useI18n()
  const c = t.visualProof
  const proof = useStore($reviewVisualProof)
  const [open, setOpen] = useState(true)

  if (proof.receipts.length === 0) {
    return null
  }

  const { changed, inconclusive, match, stale, total } = proof.summary

  const chips: { key: string; label: string; tone: string }[] =
    stale === total
      ? [{ key: 'stale', label: c.allStale, tone: 'text-(--ui-text-tertiary) line-through' }]
      : [
          changed ? { key: 'changed', label: `${changed} ${c.changed}`, tone: OUTCOME_TONE.changed } : null,
          inconclusive
            ? { key: 'inconclusive', label: `${inconclusive} ${c.inconclusive}`, tone: OUTCOME_TONE.inconclusive }
            : null,
          match ? { key: 'match', label: `${match} ${c.match}`, tone: OUTCOME_TONE.match } : null,
          stale ? { key: 'stale', label: `${stale} ${c.allStale}`, tone: 'text-(--ui-text-tertiary)' } : null
        ].filter(chip => chip !== null)

  return (
    <section
      className="shrink-0 border-b border-(--ui-stroke-secondary) px-2.5 pb-2"
      data-slot="review-visual-proof"
      data-suppress-pane-reveal-side=""
    >
      <button
        aria-expanded={open}
        className="flex w-full min-w-0 items-center gap-1.5 py-1 text-left text-[0.7rem] text-(--ui-text-secondary)"
        onClick={() => setOpen(value => !value)}
        type="button"
      >
        <Codicon aria-hidden name={open ? 'chevron-down' : 'chevron-right'} size="0.75rem" />
        <Codicon aria-hidden name="eye" size="0.75rem" />
        <span className="shrink-0 font-medium">{c.title}</span>
        <span className="flex min-w-0 flex-1 flex-wrap justify-end gap-x-2" data-slot="review-visual-proof-summary">
          {chips.map(chip => (
            <span className={cn('truncate', chip.tone)} key={chip.key}>
              {chip.label}
            </span>
          ))}
        </span>
      </button>
      {open && (
        <ul className="flex flex-col gap-2 pt-1">
          {proof.receipts.map(receipt => (
            <ProofRow key={receipt.id} receipt={receipt} />
          ))}
        </ul>
      )}
    </section>
  )
}

function ProofRow({ receipt }: { receipt: VisualProofReceipt }) {
  const { t } = useI18n()
  const c = t.visualProof
  const vp = receipt.viewport
  const outcomeLabel = { changed: c.changed, inconclusive: c.inconclusive, match: c.match }[receipt.outcome]
  const staleLabel = receipt.stale === 'commit' ? c.staleCommit : receipt.stale === 'worktree' ? c.staleWorktree : null
  const maskRects = receipt.masks.flatMap(mask => (mask.rect ? [mask.rect] : []))

  return (
    <li
      className={cn('flex flex-col gap-1 text-[0.68rem]', staleLabel && 'opacity-60')}
      data-outcome={receipt.outcome}
      data-slot="review-visual-proof-row"
      data-stale={receipt.stale ?? ''}
    >
      <div className="flex min-w-0 items-baseline gap-1.5">
        <span className="min-w-0 flex-1 truncate text-(--ui-text-secondary)" title={receipt.step}>
          {receipt.step}
        </span>
        <span className={cn('shrink-0 font-medium', staleLabel ? 'line-through' : OUTCOME_TONE[receipt.outcome])}>
          {outcomeLabel}
        </span>
      </div>
      <div className="truncate font-mono text-[0.62rem] text-(--ui-text-tertiary)">
        {[receipt.baseline, vp ? `${vp.width}×${vp.height}` : null, receipt.sha.slice(0, 7)]
          .filter(Boolean)
          .join(' · ')}
      </div>
      {staleLabel && <div className="text-[0.64rem] text-amber-600 dark:text-amber-400">{staleLabel}</div>}
      {vp && (receipt.regions.length > 0 || maskRects.length > 0) && (
        <svg
          aria-label={c.regionMap(receipt.step)}
          className="w-full rounded-sm border border-(--ui-stroke-secondary) bg-(--ui-surface-secondary,transparent)"
          data-slot="review-visual-proof-map"
          role="img"
          viewBox={`0 0 ${vp.width} ${vp.height}`}
        >
          {maskRects.map(([x, y, w, h], index) => (
            <rect
              data-kind="mask"
              fill="currentColor"
              height={h}
              key={`m${index}`}
              opacity={0.12}
              width={w}
              x={x}
              y={y}
            />
          ))}
          {receipt.regions.map(([x, y, w, h], index) => (
            <rect
              data-kind="region"
              fill="rgb(245 158 11 / 0.25)"
              height={h}
              key={`r${index}`}
              stroke="rgb(245 158 11)"
              strokeWidth={Math.max(2, vp.width / 200)}
              width={w}
              x={x}
              y={y}
            />
          ))}
        </svg>
      )}
      {(receipt.regions.length > 0 || maskRects.length > 0) && (
        <div className="text-[0.62rem] text-(--ui-text-tertiary)">
          {[
            receipt.regions.length ? c.regions(receipt.regions.length) : null,
            maskRects.length ? c.masked(maskRects.length) : null
          ]
            .filter(Boolean)
            .join(' · ')}
        </div>
      )}
      {receipt.outcome !== 'match' && receipt.reasons[0] && (
        <div className="line-clamp-2 text-[0.62rem] text-(--ui-text-tertiary)">{receipt.reasons[0]}</div>
      )}
    </li>
  )
}
