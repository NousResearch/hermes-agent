import { type ChangeEvent, useRef, useState } from 'react'

import { useI18n } from '@/i18n'

import { chartChecks } from './chart-data'
import { checkSourceFile, MAX_SOURCE_CHECK_BYTES, type SourceCheck } from './chart-source'
import {
  type ChartNoteKey,
  type ChartProvenance,
  type ChartProvenanceKey,
  type ChartSpec,
  NOTE_KEYS,
  PROVENANCE_KEYS
} from './chart-spec'

type Desktop = ReturnType<typeof useI18n>['t']['desktop']

const NOTE_LABEL: Record<ChartNoteKey, (d: Desktop) => string> = {
  aggregation: d => d.chartNoteAggregation,
  denominator: d => d.chartNoteDenominator,
  filters: d => d.chartNoteFilters,
  missing: d => d.chartNoteMissing,
  source: d => d.chartNoteSource
}

const PROVENANCE_LABEL: Record<ChartProvenanceKey, (d: Desktop) => string> = {
  file: d => d.chartProvenanceFile,
  range: d => d.chartProvenanceRange,
  run: d => d.chartProvenanceRun,
  sha256: d => d.chartProvenanceSha256,
  sheet: d => d.chartProvenanceSheet
}

type CheckState = SourceCheck | { state: 'checking' } | null

const MIB = 1024 * 1024

// Checks the stated source hash against a file the user picks. Only that pick
// is read; the fence's own file name is display text. A match is reported with
// the time it was checked and nothing more: later edits are not watched.
function SourceCheckRow({ expected, onStale }: { expected: string | undefined; onStale: (stale: boolean) => void }) {
  const { t } = useI18n()
  const d = t.desktop
  const input = useRef<HTMLInputElement>(null)
  const latest = useRef(0)
  const [check, setCheck] = useState<CheckState>(null)

  if (!expected) {
    return (
      <div className="contents" data-source-state="unverified">
        <dt>{d.chartSourceCheck}</dt>
        <dd className="text-foreground">{d.chartSourceUnverified}</dd>
      </div>
    )
  }

  const onPick = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0]
    // Cleared so picking the same file again (after editing it) fires again.
    event.currentTarget.value = ''

    if (!file) {
      return
    }

    const id = ++latest.current
    setCheck({ state: 'checking' })
    const result = await checkSourceFile(file, expected)

    if (id === latest.current) {
      setCheck(result)
      onStale(result.state === 'stale')
    }
  }

  const state = check?.state ?? 'unchecked'

  const message = (() => {
    switch (check?.state) {
      case undefined:
        return d.chartSourceUnchecked
      case 'checking':
        return d.chartSourceChecking
      case 'match':
        return d.chartSourceMatch(check.fileName, new Date(check.at).toLocaleTimeString())
      case 'stale':
        return d.chartSourceStale(check.fileName)
      case 'too-large':
        return d.chartSourceTooLarge(check.fileName, `${MAX_SOURCE_CHECK_BYTES / MIB} MiB`)
      case 'error':
        return d.chartSourceError(check.fileName)
    }
  })()

  return (
    <div className="contents" data-source-state={state}>
      <dt>{d.chartSourceCheck}</dt>
      <dd className="text-foreground">
        <span className={state === 'stale' ? 'text-(--ui-orange)' : undefined} role="status">
          {message}
        </span>{' '}
        <button
          className="underline underline-offset-2 hover:text-foreground disabled:opacity-50"
          disabled={state === 'checking'}
          onClick={() => input.current?.click()}
          type="button"
        >
          {state === 'unchecked' || state === 'checking' ? d.chartSourceCheckButton : d.chartSourceCheckAgain}
        </button>
        <input className="hidden" data-slot="chart-source-input" onChange={onPick} ref={input} type="file" />
      </dd>
    </div>
  )
}

// How the numbers were made, beside the chart: what the fence states (only
// the keys it gave) and what can be counted from its own values. Collapsed by
// default; absent when there is nothing of either.
export function ChartNotes({ spec }: { spec: ChartSpec }) {
  const { t } = useI18n()
  const [stale, setStale] = useState(false)
  const checks = chartChecks(spec)
  const stated = NOTE_KEYS.filter(key => spec.notes[key])
  const provenance: ChartProvenance = spec.provenance
  const sourced = PROVENANCE_KEYS.filter(key => provenance[key])

  if (stated.length === 0 && sourced.length === 0 && checks.missing.length === 0 && !checks.datesUnordered) {
    return null
  }

  return (
    <details
      className="text-xs text-muted-foreground"
      data-slot="chart-notes"
      data-stale={stale || undefined}
      open={checks.datesUnordered || stale}
    >
      <summary className="cursor-pointer select-none">
        {t.desktop.chartAssumptions}
        {stale && <span className="ms-2 text-(--ui-orange)">{t.desktop.chartSourceStaleBadge}</span>}
      </summary>
      <dl className="mt-1 grid grid-cols-[max-content_1fr] gap-x-3 gap-y-0.5">
        {stated.map(key => (
          <div className="contents" key={key}>
            <dt>{NOTE_LABEL[key](t.desktop)}</dt>
            <dd className="text-foreground">{spec.notes[key]}</dd>
          </div>
        ))}
        {sourced.map(key => (
          <div className="contents" key={`provenance:${key}`}>
            <dt>{PROVENANCE_LABEL[key](t.desktop)}</dt>
            <dd className={key === 'sha256' ? 'break-all font-mono text-foreground' : 'text-foreground'}>
              {provenance[key]}
            </dd>
          </div>
        ))}
        {sourced.length > 0 && <SourceCheckRow expected={provenance.sha256} onStale={setStale} />}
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
      {sourced.length > 0 && <p className="mt-1">{t.desktop.chartProvenanceStated}</p>}
    </details>
  )
}
