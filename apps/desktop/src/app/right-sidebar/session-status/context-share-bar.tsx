import { compactNumber } from '@hermes/shared'
import { type ReactElement, useState } from 'react'

import type { CompactConversationAction } from '@/app/shell/hooks/use-compact-conversation'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { ContextLedgerSegment, ContextLedgerSummary } from '@/lib/session-materials'

import { useSessionStatusCopy } from './session-status-copy'

interface ContextShareBarProps {
  compact: CompactConversationAction
  ledger: ContextLedgerSummary
  loading: boolean
  toolCalls?: number
  turns?: number
}

const pct = (value: number) => `${Math.max(0, Math.min(100, value * 100)).toFixed(value > 0 && value < 0.1 ? 1 : 0)}%`

const approx = (estimated: boolean) => (estimated ? '~' : '')

function buildQuickStats(
  copy: ReturnType<typeof useSessionStatusCopy>,
  ledger: ContextLedgerSummary,
  turns?: number,
  toolCalls?: number
): string[] {
  const stats: string[] = []

  if (ledger.cacheHitPct !== null) {
    stats.push(`${copy.cacheHit} ${Math.round(ledger.cacheHitPct)}%`)
  }

  if (ledger.costUsd !== null) {
    stats.push(`$${ledger.costUsd.toFixed(ledger.costUsd < 1 ? 3 : 2)}`)
  }

  if (turns !== undefined && toolCalls !== undefined && (turns > 0 || toolCalls > 0)) {
    stats.push(`${turns}/${toolCalls}`)
  }

  return stats
}

interface ContextLedgerDetailsProps {
  active: null | string
  copy: ReturnType<typeof useSessionStatusCopy>
  filesOpen: boolean
  hasWindow: boolean
  labelOf: (segment: ContextLedgerSegment) => string
  ledger: ContextLedgerSummary
  selected: null | string
  setFilesOpen: (updater: (open: boolean) => boolean) => void
  setHovered: (id: null | string) => void
  toggleSelected: (id: string) => void
}

function ContextLedgerDetails({
  active,
  copy,
  filesOpen,
  hasWindow,
  labelOf,
  ledger,
  selected,
  setFilesOpen,
  setHovered,
  toggleSelected
}: ContextLedgerDetailsProps): ReactElement {
  const groups: Array<{ label: string; rows: ContextLedgerSegment[] }> = [
    { label: copy.conversationGroup, rows: ledger.conversationSegments },
    { label: copy.setupGroup, rows: ledger.setupSegments }
  ]

  return (
    <div className="ss-context-details" data-testid="context-details" id="ss-context-details">
      <div className="ss-ledger" data-testid="context-ledger">
        {groups.map(
          group =>
            group.rows.length > 0 && (
              <div className="ss-ledger" key={group.label}>
                <p className="ss-group-label">{group.label}</p>
                {group.rows.map(segment => {
                  const expandable = segment.id === 'rules' && ledger.contextFiles.length > 0

                  return (
                    <div className="ss-row-wrap" key={segment.id}>
                      <button
                        aria-controls={expandable ? 'ss-context-files' : undefined}
                        aria-expanded={expandable ? filesOpen : undefined}
                        aria-pressed={selected === segment.id}
                        className="ss-row"
                        data-active={active === segment.id ? '' : undefined}
                        data-cat={segment.id}
                        data-row={segment.id}
                        onBlur={() => setHovered(null)}
                        onClick={() => {
                          toggleSelected(segment.id)

                          if (expandable) {
                            setFilesOpen(open => !open)
                          }
                        }}
                        onFocus={() => setHovered(segment.id)}
                        onMouseEnter={() => setHovered(segment.id)}
                        onMouseLeave={() => setHovered(null)}
                        type="button"
                      >
                        <span aria-hidden className="ss-dot" data-cat={segment.id} />
                        <span className="ss-truncate">{labelOf(segment)}</span>
                        <span className="ss-tokens ss-num">~{compactNumber(segment.tokens)}</span>
                        <span className="ss-pct ss-num">{pct(segment.shareOfUsed)}</span>
                        <span aria-hidden className="ss-expand">
                          {expandable && <Codicon name={filesOpen ? 'chevron-down' : 'chevron-right'} size="0.75rem" />}
                        </span>
                      </button>

                      {expandable && filesOpen && (
                        <ul
                          aria-label={copy.contextFiles}
                          className="ss-files-detail"
                          data-testid="context-files"
                          id="ss-context-files"
                        >
                          {ledger.contextFiles.map(file => (
                            <li data-loaded={file.loaded} key={`${file.path}:${file.label}`} title={file.path}>
                              <span className="ss-truncate">{file.label || file.path}</span>
                              <span className="ss-num">~{compactNumber(file.est_tokens)}</span>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )
                })}
              </div>
            )
        )}

        {hasWindow && ledger.freeTokens > 0 && (
          <p className="ss-group-label ss-num">
            {copy.freeSpace} · {compactNumber(ledger.freeTokens)}
          </p>
        )}
      </div>

      <dl className="ss-telemetry" data-testid="telemetry">
        <Metric label={copy.input} value={compactNumber(ledger.inputTokens)} />
        <Metric label={copy.output} value={compactNumber(ledger.outputTokens)} />
        <Metric
          label={copy.cacheHit}
          value={ledger.cacheHitPct === null ? '—' : `${Math.round(ledger.cacheHitPct)}%`}
        />
        <Metric label={copy.speed} value={ledger.avgTps === null ? '—' : `${ledger.avgTps.toFixed(1)} tok/s`} />
        <Metric
          label={copy.cost}
          value={ledger.costUsd === null ? '—' : `$${ledger.costUsd.toFixed(ledger.costUsd < 1 ? 3 : 2)}`}
        />
        <Metric label={copy.compressions} value={String(ledger.compressions)} />
      </dl>
    </div>
  )
}

/** Calm Portal Context card: glanceable percentage, pill share bar & 1-line summary at rest;
 *  full category ledger, context_files drill-down and telemetry expand on click. */
export function ContextShareBar({ compact, ledger, loading, toolCalls, turns }: ContextShareBarProps): ReactElement {
  const copy = useSessionStatusCopy()
  const { t } = useI18n()
  const categoryNames = new Map(
    Object.entries(t.shell.statusbar.contextUsagePanel.categories as Record<string, string | undefined>)
  )
  const [hovered, setHovered] = useState<null | string>(null)
  const [selected, setSelected] = useState<null | string>(null)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [filesOpen, setFilesOpen] = useState(false)
  const active = hovered ?? selected
  const hasWindow = ledger.limit > 0
  const labelOf = (segment: ContextLedgerSegment) => categoryNames.get(segment.id) ?? segment.label
  const segmentTotal = ledger.segments.reduce((sum, segment) => sum + segment.tokens, 0)
  const barBase = hasWindow ? ledger.limit : Math.max(segmentTotal, ledger.used, 1)
  const toggleSelected = (id: string) => setSelected(current => (current === id ? null : id))
  const nothing = !ledger.segments.length && ledger.used <= 0
  const quickStats = buildQuickStats(copy, ledger, turns, toolCalls)

  return (
    <section
      aria-label={copy.contextTitle}
      className="ss-section ss-context"
      data-active={active ?? undefined}
      data-section="context"
    >
      <div className="ss-section-head">
        <span className="ss-section-lead">
          <span>{copy.contextTitle}</span>
          {ledger.estimated && !nothing && <span className="ss-count-pill">{copy.estimatedNote}</span>}
        </span>

        {!compact.unavailable && (
          <Tip label={compact.busy ? copy.compactBusy : copy.compactHint}>
            <button
              className="ss-head-action"
              disabled={compact.busy || compact.pending}
              onClick={compact.onRequest}
              type="button"
            >
              <Codicon name={compact.pending ? 'loading' : 'archive'} size="0.75rem" spinning={compact.pending} />
              {copy.compact}
            </button>
          </Tip>
        )}
      </div>

      <div className="ss-card ss-card-pad">
        {nothing ? (
          <p className="ss-muted">{loading ? copy.loading : copy.contextEmpty}</p>
        ) : (
          <>
            <div className="ss-context-hero">
              <div className="ss-context-figure">
                {hasWindow && (
                  <span className="ss-context-pct ss-num">
                    {approx(ledger.estimated)}
                    {Math.round(ledger.percent)}%
                  </span>
                )}
                <span className="ss-context-ratio ss-num" data-testid="context-summary">
                  {approx(ledger.estimated)}
                  {compactNumber(ledger.used)}
                  {hasWindow ? ` / ${compactNumber(ledger.limit)}` : ''}
                </span>
              </div>

              <button
                aria-controls="ss-context-details"
                aria-expanded={detailsOpen}
                className="ss-disclosure-btn"
                data-testid="context-details-toggle"
                onClick={() => setDetailsOpen(open => !open)}
                type="button"
              >
                <span>{copy.details}</span>
                <Codicon name={detailsOpen ? 'chevron-up' : 'chevron-down'} size="0.75rem" />
              </button>
            </div>

            <div aria-label={copy.contextTitle} className="ss-sharebar" data-testid="context-sharebar" role="group">
              {ledger.segments.map(segment => (
                <Tip key={segment.id} label={`${labelOf(segment)} · ${compactNumber(segment.tokens)}`}>
                  <button
                    aria-label={`${labelOf(segment)} ${compactNumber(segment.tokens)}`}
                    aria-pressed={selected === segment.id}
                    className="ss-seg"
                    data-active={active === segment.id ? '' : undefined}
                    data-cat={segment.id}
                    data-segment={segment.id}
                    onBlur={() => setHovered(null)}
                    onClick={() => {
                      setDetailsOpen(true)
                      toggleSelected(segment.id)
                    }}
                    onFocus={() => setHovered(segment.id)}
                    onMouseEnter={() => setHovered(segment.id)}
                    onMouseLeave={() => setHovered(null)}
                    style={{ width: pct(segment.tokens / barBase) }}
                    type="button"
                  />
                </Tip>
              ))}
              {hasWindow && ledger.compactionThresholdPercent > 0 && (
                <span
                  aria-hidden
                  className="ss-needle"
                  data-testid="context-needle"
                  style={{ insetInlineStart: `${ledger.compactionThresholdPercent}%` }}
                />
              )}
            </div>

            {quickStats.length > 0 && (
              <p className="ss-context-foot ss-num">
                {quickStats.map((stat, index) => (
                  <span key={stat}>
                    {index > 0 && <span className="ss-meta-sep"> · </span>}
                    {stat}
                  </span>
                ))}
              </p>
            )}

            {detailsOpen && (
              <ContextLedgerDetails
                active={active}
                copy={copy}
                filesOpen={filesOpen}
                hasWindow={hasWindow}
                labelOf={labelOf}
                ledger={ledger}
                selected={selected}
                setFilesOpen={setFilesOpen}
                setHovered={setHovered}
                toggleSelected={toggleSelected}
              />
            )}
          </>
        )}
      </div>
    </section>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="ss-metric">
      <dt>{label}</dt>
      <dd className="ss-num">{value}</dd>
    </div>
  )
}
