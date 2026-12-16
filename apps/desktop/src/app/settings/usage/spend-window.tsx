import { compactNumber } from '@hermes/shared'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { getRequestWindow } from '@/hermes'
import { useI18n } from '@/i18n'
import { AlertCircle } from '@/lib/icons'
import { notify } from '@/store/notifications'
import type { RequestWindowBucket, RequestWindowResponse } from '@/types/hermes'

import type { AgentUsageScope } from './load'
import {
  localInputValue,
  mergeRequestWindows,
  WINDOW_KINDS,
  windowBounds,
  windowExport,
  windowExportFilename,
  type WindowFilters,
  windowQueryKey
} from './window'

const ALL = 'all'
const HOUR_MS = 3_600_000

interface WindowResult {
  error: string
  /** The query (bounds, filters, agents) `window` answers; export refuses it once the screen asks another. */
  key: string
  loading: boolean
  unsupported: boolean
  window: RequestWindowResponse | null
}

const isMissingRoute = (error: unknown) =>
  /\b404\b|not found/i.test(error instanceof Error ? error.message : String(error))

/** One window for the machine's agents: each scope asks its own profile, answers fold together and a
 *  partial failure keeps every answer it got (the same shape as the period usage loader). */
async function loadWindow(
  start: number,
  end: number,
  filters: WindowFilters,
  scopes: readonly AgentUsageScope[]
): Promise<{ error: string; window: RequestWindowResponse }> {
  const asks = scopes.length
    ? scopes.map(scope => getRequestWindow(start, end, filters, scope))
    : [getRequestWindow(start, end, filters)]
  const settled = await Promise.allSettled(asks)
  const answered = settled.flatMap(outcome => (outcome.status === 'fulfilled' ? [outcome.value] : []))
  const rejected = settled.find(outcome => outcome.status === 'rejected')

  if (answered.length === 0) {
    throw rejected?.status === 'rejected' ? rejected.reason : new Error('Usage is unavailable.')
  }

  const reason = rejected?.status === 'rejected' ? rejected.reason : null

  return {
    error: reason ? (reason instanceof Error ? reason.message : String(reason)) : '',
    window: mergeRequestWindows(answered)
  }
}

const usd = (value: number) => (value > 0 && value < 0.01 ? `$${value.toFixed(4)}` : `$${value.toFixed(2)}`)

function BucketRow({ bucket, label, strong }: { bucket: RequestWindowBucket; label: string; strong?: boolean }) {
  const cell = 'px-2 py-1.5 text-right tabular-nums'

  return (
    <tr className={strong ? 'border-t border-(--ui-border-subtle) font-medium' : undefined}>
      <td className="py-1.5 pr-2 text-left">{label}</td>
      <td className={cell}>{compactNumber(bucket.requests)}</td>
      <td className={cell}>{compactNumber(bucket.input_tokens)}</td>
      <td className={cell}>{compactNumber(bucket.cache_read_tokens)}</td>
      <td className={cell}>{compactNumber(bucket.cache_write_tokens)}</td>
      <td className={cell}>{compactNumber(bucket.output_tokens)}</td>
      <td className={cell}>{bucket.observed_usd ? usd(bucket.observed_usd) : '—'}</td>
      <td className={cell}>{bucket.estimated_usd ? usd(bucket.estimated_usd) : '—'}</td>
    </tr>
  )
}

/** Settings ▸ Usage ▸ Custom: any local-time window down to the minute (crossing midnight included),
 *  read from the request ledger, filtered by provider and source, itemized by token kind and by chat /
 *  subagent / background work, billed spend apart from estimates, missing data said out loud, and a
 *  JSON export of the redacted per-request rows. */
export function SpendWindow({ scopes }: { scopes: readonly AgentUsageScope[] }) {
  const { t } = useI18n()
  const copy = t.commandCenter.spendWindow
  const [from, setFrom] = useState(() => localInputValue(new Date(Date.now() - HOUR_MS)))
  const [to, setTo] = useState(() => localInputValue(new Date(Date.now() + 60_000)))
  const [provider, setProvider] = useState(ALL)
  const [source, setSource] = useState(ALL)
  const [reloadToken, setReloadToken] = useState(0)
  const [result, setResult] = useState<WindowResult>({
    error: '',
    key: '',
    loading: false,
    unsupported: false,
    window: null
  })
  const requestRef = useRef(0)
  const bounds = useMemo(() => windowBounds(from, to), [from, to])

  const filters = useMemo<WindowFilters>(
    () => ({ provider: provider === ALL ? '' : provider, source: source === ALL ? '' : source }),
    [provider, source]
  )

  const queryKey = useMemo(() => (bounds ? windowQueryKey(bounds, filters, scopes) : ''), [bounds, filters, scopes])

  useEffect(() => {
    if (!bounds) {
      return // an answer still in flight lands under a key the screen no longer asks, so it never exports
    }

    const key = windowQueryKey(bounds, filters, scopes)
    const requestId = ++requestRef.current
    setResult(previous => ({ ...previous, error: '', loading: true }))

    loadWindow(bounds.start, bounds.end, filters, scopes).then(
      loaded => {
        if (requestRef.current === requestId) {
          setResult({ error: loaded.error, key, loading: false, unsupported: false, window: loaded.window })
        }
      },
      (error: unknown) => {
        if (requestRef.current === requestId) {
          setResult({
            error: error instanceof Error ? error.message : String(error),
            key,
            loading: false,
            unsupported: isMissingRoute(error),
            window: null
          })
        }
      }
    )
  }, [bounds, filters, reloadToken, scopes])

  const report = result.window
  // Only an answer to exactly the question on screen, settled (not mid-reload), may be written out.
  const exportable = report && !result.loading && queryKey !== '' && result.key === queryKey ? report : null

  const onExport = useCallback(() => {
    if (!exportable) {
      return
    }

    const blob = new Blob([JSON.stringify(windowExport(exportable, filters), null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = windowExportFilename(exportable)
    anchor.click()
    URL.revokeObjectURL(url)
    notify({ durationMs: 2_000, kind: 'success', message: copy.exported })
  }, [copy.exported, exportable, filters])

  const providers = report?.providers ?? []
  const sources = report?.sources ?? []

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4 pb-2" data-testid="usage-spend-window">
      <div className="flex flex-wrap items-end gap-2">
        <label className="grid gap-1 text-[0.65rem] text-(--ui-text-tertiary)">
          {copy.from}
          <Input
            aria-label={copy.from}
            className="h-7 w-48 text-xs"
            max={to}
            onChange={event => setFrom(event.target.value)}
            type="datetime-local"
            value={from}
          />
        </label>
        <label className="grid gap-1 text-[0.65rem] text-(--ui-text-tertiary)">
          {copy.to}
          <Input
            aria-label={copy.to}
            className="h-7 w-48 text-xs"
            min={from}
            onChange={event => setTo(event.target.value)}
            type="datetime-local"
            value={to}
          />
        </label>
        <Select onValueChange={setProvider} value={provider}>
          <SelectTrigger aria-label={copy.provider} className="h-7 w-40 text-xs" size="sm">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL}>{copy.allProviders}</SelectItem>
            {providers.map(name => (
              <SelectItem key={name} value={name}>
                {name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Select onValueChange={setSource} value={source}>
          <SelectTrigger aria-label={copy.source} className="h-7 w-36 text-xs" size="sm">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL}>{copy.allSources}</SelectItem>
            {sources.map(name => (
              <SelectItem key={name} value={name}>
                {name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button disabled={!exportable || exportable.rows.length === 0} onClick={onExport} size="xs" variant="outline">
          {copy.export}
        </Button>
      </div>

      {!bounds ? (
        <p className="text-[length:var(--conversation-caption-font-size)] text-destructive">{copy.invalidRange}</p>
      ) : result.unsupported ? (
        <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)">
          {copy.unsupported}
        </p>
      ) : !report ? (
        result.loading ? (
          <PageLoader className="min-h-32" label={copy.loading} />
        ) : (
          <div className="flex items-center gap-2 text-[length:var(--conversation-caption-font-size)] text-destructive">
            <AlertCircle className="size-3.5" />
            {result.error}
            <Button onClick={() => setReloadToken(token => token + 1)} size="xs" variant="text">
              {copy.retry}
            </Button>
          </div>
        )
      ) : (
        <>
          {result.error && (
            <span className="inline-flex items-center gap-1 text-[length:var(--conversation-caption-font-size)] text-destructive">
              <AlertCircle className="size-3.5" />
              {copy.partial(result.error)}
            </span>
          )}
          {report.total.requests === 0 ? (
            <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
              {copy.empty}
            </p>
          ) : (
            <table className="w-full text-[length:var(--conversation-caption-font-size)]">
              <thead className="text-[0.625rem] uppercase tracking-[0.06em] text-(--ui-text-tertiary)">
                <tr>
                  <th className="pb-1 pr-2 text-left font-medium">{copy.kind}</th>
                  <th className="px-2 pb-1 text-right font-medium">{copy.requests}</th>
                  <th className="px-2 pb-1 text-right font-medium">{copy.input}</th>
                  <th className="px-2 pb-1 text-right font-medium">{copy.cacheRead}</th>
                  <th className="px-2 pb-1 text-right font-medium">{copy.cacheWrite}</th>
                  <th className="px-2 pb-1 text-right font-medium">{copy.output}</th>
                  <th className="px-2 pb-1 text-right font-medium">{copy.observed}</th>
                  <th className="px-2 pb-1 text-right font-medium">{copy.estimated}</th>
                </tr>
              </thead>
              <tbody>
                {WINDOW_KINDS.map(kind => (
                  <BucketRow bucket={report.by_kind[kind]} key={kind} label={copy.kinds[kind]} />
                ))}
                <BucketRow bucket={report.total} label={copy.kinds.total} strong />
              </tbody>
            </table>
          )}
          <p className="text-[0.65rem] text-(--ui-text-tertiary)">{copy.observedHint}</p>
          {report.total.unpriced_requests > 0 && (
            <p className="text-[0.65rem] text-(--ui-text-secondary)">{copy.unpriced(report.total.unpriced_requests)}</p>
          )}
          {report.attribution === false && (
            <p className="text-[0.65rem] text-(--ui-text-tertiary)" data-testid="usage-window-attribution-off">
              {copy.attributionOff}
            </p>
          )}
          {report.unrecorded.replies > 0 && (
            <p
              className="flex items-start gap-1 text-[0.65rem] text-(--ui-text-secondary)"
              data-testid="usage-window-unrecorded"
            >
              <AlertCircle className="mt-px size-3 shrink-0" />
              {copy.unrecorded(report.unrecorded.replies, report.unrecorded.sessions)}
            </p>
          )}
        </>
      )}
    </div>
  )
}
