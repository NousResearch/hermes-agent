import { useI18n } from '@/i18n'

import { chartChecks } from './chart-data'
import { type ChartNoteKey, type ChartSpec, NOTE_KEYS } from './chart-spec'

type Desktop = ReturnType<typeof useI18n>['t']['desktop']

const NOTE_LABEL: Record<ChartNoteKey, (d: Desktop) => string> = {
  aggregation: d => d.chartNoteAggregation,
  denominator: d => d.chartNoteDenominator,
  filters: d => d.chartNoteFilters,
  missing: d => d.chartNoteMissing,
  source: d => d.chartNoteSource
}

// How the numbers were made, beside the chart: what the fence states (only
// the keys it gave) and what can be counted from its own values. Collapsed by
// default; absent when there is nothing of either.
export function ChartNotes({ spec }: { spec: ChartSpec }) {
  const { t } = useI18n()
  const checks = chartChecks(spec)
  const stated = NOTE_KEYS.filter(key => spec.notes[key])

  if (stated.length === 0 && checks.missing.length === 0 && !checks.datesUnordered) {
    return null
  }

  return (
    <details className="text-xs text-muted-foreground" data-slot="chart-notes" open={checks.datesUnordered}>
      <summary className="cursor-pointer select-none">{t.desktop.chartAssumptions}</summary>
      <dl className="mt-1 grid grid-cols-[max-content_1fr] gap-x-3 gap-y-0.5">
        {stated.map(key => (
          <div className="contents" key={key}>
            <dt>{NOTE_LABEL[key](t.desktop)}</dt>
            <dd className="text-foreground">{spec.notes[key]}</dd>
          </div>
        ))}
        {checks.missing.map(entry => (
          <div className="contents" key={`missing:${entry.name}`}>
            <dt>{t.desktop.chartNoteCounted}</dt>
            <dd className="text-foreground">{t.desktop.chartMissingCount(entry.name, entry.missing, entry.total)}</dd>
          </div>
        ))}
      </dl>
      {checks.datesUnordered && (
        <p className="mt-1 text-(--ui-orange)" role="note">
          {t.desktop.chartDatesUnordered}
        </p>
      )}
      {stated.length > 0 && <p className="mt-1">{t.desktop.chartStatedNote}</p>}
    </details>
  )
}
