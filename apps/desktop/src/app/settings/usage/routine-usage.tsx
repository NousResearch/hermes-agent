import { compactNumber } from '@hermes/shared'
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { type CronJobUsage, pauseCronJob } from '@/hermes'
import { useI18n } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { notifyError } from '@/store/notifications'

import { CRON_ROUTE } from '../../routes'
import { formatUsd, rankRoutines } from '../../routines/routine-cost'
import { type RoutineCostCopy, useRoutineCostCopy } from '../../routines/routine-cost-copy'
import { capitalized, formatMoment } from '../../routines/routine-schedule'
import { ROUTINE_USAGE_QUERY } from '../../routines/routine-usage-query'
import { selectRoutine } from '../../routines/routines-store'
import { SettingsCard } from '../settings-card'

import { type LabeledUsageScope, loadRoutineUsage, type ScopedRoutineUsage } from './routine-load'

/** The period's routine figures for these agents (undefined while the first read is out, null when it
 *  failed outright). It shares the routine spend key, so a run change or the page's Refresh
 *  re-reads it with every other routine figure; a stale answer never stands in for another pick. */
function useRoutineUsage(period: number, scopes: readonly LabeledUsageScope[]) {
  const scopeKey = scopes.map(scope => `${scope.connectionId ?? ''}\0${scope.profile}`).join('\n')

  const query = useQuery(
    {
      queryFn: () => loadRoutineUsage(period, scopes),
      queryKey: [ROUTINE_USAGE_QUERY, 'agents', period, scopeKey],
      retry: false
    },
    queryClient
  )

  return {
    refresh: () => void query.refetch(),
    result: query.isPending ? undefined : query.isError ? null : query.data
  }
}

const rowKey = (row: ScopedRoutineUsage) => `${row.scope.connectionId ?? ''}\0${row.scope.profile}\0${row.job_id}`

interface RoutineUsageCardProps {
  period: number
  scopes: readonly LabeledUsageScope[]
}

/** Settings ▸ Usage: the recurring work, most expensive first, beside (never inside) the chat totals
 *  above. Each row says what its checks did, and pausing it asks first. */
export function RoutineUsageCard({ period, scopes }: RoutineUsageCardProps) {
  const copy = useRoutineCostCopy()
  const { locale } = useI18n()
  const navigate = useNavigate()
  const [confirming, setConfirming] = useState<null | string>(null)

  const { refresh, result } = useRoutineUsage(period, scopes)

  if (result === undefined) {
    return null
  }

  const { basis, rows } = rankRoutines(result?.rows ?? [])
  const ran = rows.filter(row => row.checks > 0)

  const pause = async (row: ScopedRoutineUsage) => {
    setConfirming(null)

    try {
      await pauseCronJob(row.job_id, row.scope)
      refresh()
    } catch (error) {
      notifyError(error, copy.pauseFailed(row.name))
    }
  }

  const open = (row: ScopedRoutineUsage) => {
    selectRoutine({ id: row.job_id, profile: row.scope.profile })
    void navigate(CRON_ROUTE)
  }

  return (
    <SettingsCard aria-labelledby="usage-routines-title" data-usage-routines="">
      <div className="usage-routines-head">
        <h2 className="usage-routines-title" id="usage-routines-title">
          {copy.cardTitle}
        </h2>
        <p className="usage-routines-description">{copy.cardDescription}</p>
      </div>
      {result && !result.unavailable && result.missingAgents.length > 0 && (
        <p className="usage-routines-note" data-routine-missing="">
          {copy.missingAgents(result.missingAgents.join(', '))}
        </p>
      )}
      {!result || result.unavailable ? (
        <p className="usage-routines-note">{copy.unavailable}</p>
      ) : ran.length === 0 ? (
        <p className="usage-routines-note">{copy.noneInPeriod}</p>
      ) : (
        <>
          <div className="usage-routines-scroll">
            <table className="usage-routines-table">
              <thead>
                <tr>
                  <th scope="col">{copy.columns.routine}</th>
                  <th scope="col">{copy.columns.checks}</th>
                  <th scope="col">{copy.columns.tokens}</th>
                  <th scope="col">{copy.columns.perRun}</th>
                  <th scope="col">{copy.columns.spend}</th>
                  <th scope="col">{copy.columns.lastRun}</th>
                  <td />
                </tr>
              </thead>
              <tbody>
                {ran.map(row => (
                  <RoutineUsageRow
                    confirming={confirming === rowKey(row)}
                    copy={copy}
                    key={rowKey(row)}
                    locale={locale}
                    onCancel={() => setConfirming(null)}
                    onConfirm={() => void pause(row)}
                    onOpen={() => open(row)}
                    onPause={() => setConfirming(rowKey(row))}
                    row={row}
                    showAgent={scopes.length > 1}
                  />
                ))}
              </tbody>
            </table>
          </div>
          <p className="usage-routines-note" data-routine-rank={basis}>
            {basis === 'tokens' ? copy.rankedByTokens : copy.rankedBySpend}
          </p>
          {ran.some(row => row.history_limited) && <p className="usage-routines-note">{copy.historyLimited}</p>}
        </>
      )}
    </SettingsCard>
  )
}

interface RowProps {
  row: ScopedRoutineUsage
  copy: RoutineCostCopy
  locale: string
  showAgent: boolean
  confirming: boolean
  onPause: () => void
  onConfirm: () => void
  onCancel: () => void
  onOpen: () => void
}

function spendText(row: CronJobUsage, copy: RoutineCostCopy, locale: string): string {
  if (row.model_runs === 0) {
    return copy.noModelCall
  }

  if (row.cost_usd === null) {
    return copy.unknownShort
  }

  const amount = formatUsd(row.cost_usd, locale)

  return row.unknown_cost_runs > 0
    ? `${amount} + ${copy.unknownRuns(row.unknown_cost_runs)}`
    : row.included_runs === row.model_runs
      ? copy.includedShort
      : amount
}

function perRunText(row: CronJobUsage, locale: string): string {
  if (row.tokens_per_run === null) {
    return '—'
  }

  const tokens = compactNumber(Math.round(row.tokens_per_run))

  return row.cost_per_run === null ? tokens : `${tokens} · ${formatUsd(row.cost_per_run, locale)}`
}

function lastRunText(row: CronJobUsage, locale: string): string {
  const at = row.last_attempt_at ?? (row.last_run_at ? row.last_run_at * 1000 : null)

  return at === null ? '—' : capitalized(formatMoment(at, locale), locale)
}

function RoutineUsageRow({ confirming, copy, locale, onCancel, onConfirm, onOpen, onPause, row, showAgent }: RowProps) {
  const paused = !row.enabled || row.state === 'paused'
  const notes = [
    row.silent_checks > 0 ? copy.silentChecks(row.silent_checks) : '',
    row.retries > 0 ? copy.retries(row.retries) : '',
    row.failed > 0 ? copy.failed(row.failed) : ''
  ].filter(Boolean)

  const detail = [showAgent ? row.agentLabel : '', row.schedule_display ?? '', row.models.join(', ')].filter(Boolean)

  return (
    <>
      <tr className="usage-routines-row" data-routine-row={row.job_id}>
        <td>
          <Button className="usage-routines-name" onClick={onOpen} size="inline" type="button" variant="textStrong">
            {row.name}
          </Button>
          {detail.length > 0 && <div className="usage-routines-muted">{detail.join(' · ')}</div>}
        </td>
        <td>
          {compactNumber(row.checks)}
          {notes.length > 0 && <div className="usage-routines-muted">{notes.join(' · ')}</div>}
        </td>
        <td>{compactNumber(row.tokens)}</td>
        <td>{perRunText(row, locale)}</td>
        <td>{spendText(row, copy, locale)}</td>
        <td className="usage-routines-muted">{lastRunText(row, locale)}</td>
        <td className="usage-routines-action">
          {paused ? (
            <span className="usage-routines-muted">{copy.paused}</span>
          ) : confirming ? null : (
            <Button onClick={onPause} size="sm" type="button" variant="secondary">
              {copy.pause}
            </Button>
          )}
        </td>
      </tr>
      {confirming && (
        <tr className="usage-routines-confirm">
          <td colSpan={7}>
            <p className="usage-routines-confirm-text">
              <strong>{copy.pauseConfirm(row.name)}</strong> {copy.pauseConfirmHint}
            </p>
            <div className="usage-routines-confirm-actions">
              <Button onClick={onCancel} size="sm" type="button" variant="secondary">
                {copy.keepRunning}
              </Button>
              <Button onClick={onConfirm} size="sm" type="button">
                {copy.pause}
              </Button>
            </div>
          </td>
        </tr>
      )}
    </>
  )
}
