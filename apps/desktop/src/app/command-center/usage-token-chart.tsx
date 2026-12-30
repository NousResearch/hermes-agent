import { compactNumber } from '@hermes/shared'
import { useId } from 'react'

import { useI18n } from '@/i18n'
import { totalTokens } from '@/lib/token-usage'
import type { AnalyticsDailyEntry } from '@/types/hermes'

// Series colors describe token buckets, rather than success/warning states.
const SERIES = [
  {
    key: 'input',
    className: 'bg-sky-500/70',
    value: (row: AnalyticsDailyEntry) => row.input_tokens || 0
  },
  { key: 'cached', className: 'bg-amber-500/70', value: (row: AnalyticsDailyEntry) => row.cache_read_tokens || 0 },
  { key: 'write', className: 'bg-violet-500/70', value: (row: AnalyticsDailyEntry) => row.cache_write_tokens || 0 },
  { key: 'output', className: 'bg-emerald-500/70', value: (row: AnalyticsDailyEntry) => row.output_tokens || 0 }
] as const

/** Disjoint input/cache/output buckets share one scale and one stacked bar per day. */
export function UsageTokenChart({ daily }: { daily: AnalyticsDailyEntry[] }) {
  const { locale, t } = useI18n()
  const summaryId = useId()
  const cc = t.commandCenter
  const labels = { input: cc.uncachedInput, cached: cc.cachedInput, write: cc.cacheWrite, output: cc.output }
  const maxTokens = daily.reduce((max, row) => Math.max(max, totalTokens(row)), 1)

  return (
    <section aria-describedby={summaryId} aria-label={cc.dailyTokens} role="img">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-[0.625rem] font-medium uppercase tracking-[0.08em] text-(--ui-text-tertiary)">
          {cc.dailyTokens}
        </span>
        <span className="flex flex-wrap items-center gap-3 text-[0.65rem] text-(--ui-text-tertiary)">
          {SERIES.map(series => (
            <span className="inline-flex items-center gap-1 capitalize" key={series.key}>
              <span className={`size-2 rounded-[1px] ${series.className}`} /> {labels[series.key]}
            </span>
          ))}
        </span>
      </div>
      {daily.length === 0 ? (
        <div className="grid h-24 place-items-center text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {cc.noDailyActivity}
        </div>
      ) : (
        <>
          <div className="flex h-24 items-end gap-px">
            {daily.map(row => {
              const description = `${row.day} · ${SERIES.map(
                series => `${labels[series.key]} ${series.value(row).toLocaleString(locale)}`
              ).join(' · ')}`

              return (
                <div className="flex h-24 min-w-0 flex-1 flex-col justify-end" key={row.day} title={description}>
                  {SERIES.map(series => (
                    <div
                      className={`w-full ${series.className}`}
                      data-token-kind={series.key}
                      key={series.key}
                      style={{ height: `${(series.value(row) / maxTokens) * 100}%` }}
                    />
                  ))}
                </div>
              )
            })}
          </div>
          <div className="mt-1 flex justify-between text-[0.6rem] text-(--ui-text-tertiary)">
            <span>{daily[0]?.day}</span>
            <span>{daily[daily.length - 1]?.day}</span>
          </div>
        </>
      )}
      <span className="sr-only" id={summaryId}>
        {SERIES.map(
          series => `${labels[series.key]} ${compactNumber(daily.reduce((sum, row) => sum + series.value(row), 0))}`
        ).join(' · ')}
      </span>
    </section>
  )
}
