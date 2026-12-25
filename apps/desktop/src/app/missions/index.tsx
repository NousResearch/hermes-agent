import { useEffect, useState } from 'react'

import { getMission, listMissions } from '@/api/missions'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import type { MissionDetail, MissionRow } from '@/types/missions'

/** Poll cadence for the list and the selected mission's detail while mounted. */
export const MISSIONS_POLL_MS = 2000

export function formatAge(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return '-'
  }

  const total = Math.max(0, Math.floor(seconds))

  if (total < 60) {
    return `${total}s`
  }

  const minutes = Math.floor(total / 60)

  if (minutes < 60) {
    return `${minutes}m`
  }

  const hours = Math.floor(minutes / 60)

  if (hours < 24) {
    return `${hours}h ${minutes % 60}m`
  }

  return `${Math.floor(hours / 24)}d ${hours % 24}h`
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

function StateBadge({ state }: { state: string }) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium',
        (state === 'running' || state === 'completed') && 'bg-emerald-500/15 text-emerald-700',
        (state === 'escalated' || state === 'paused') && 'bg-amber-500/15 text-amber-700',
        state === 'evaluating' && 'bg-violet-500/15 text-violet-700',
        (state === 'sleeping' || state === 'idle' || state === 'unknown') && 'bg-slate-500/15 text-slate-700'
      )}
      data-testid="mission-state"
    >
      {state}
    </span>
  )
}

function MissionRowButton({
  onSelect,
  row,
  selected
}: {
  onSelect: (id: string) => void
  row: MissionRow
  selected: boolean
}) {
  return (
    <button
      aria-current={selected ? 'true' : undefined}
      className={cn(
        'mb-1 flex w-full flex-col items-start gap-0.5 rounded-md px-2 py-1.5 text-left text-sm hover:bg-muted/60',
        selected && 'bg-muted'
      )}
      data-testid={`mission-row-${row.id}`}
      onClick={() => onSelect(row.id)}
      type="button"
    >
      <span className="w-full truncate font-medium" title={row.title ?? row.name}>
        {row.title ?? row.name}
      </span>
      <span className="w-full truncate text-xs text-muted-foreground">{row.name}</span>
      <span className="mt-1 flex flex-wrap items-center gap-2 text-xs">
        <StateBadge state={row.state} />
        <span>cycle {row.cycle ?? '-'}</span>
        <span data-testid="mission-verdict">{row.last_verdict ?? '-'}</span>
        <span data-testid="mission-age">{formatAge(row.age_seconds)}</span>
      </span>
    </button>
  )
}

function MissionDetailPanel({ detail }: { detail: MissionDetail }) {
  const directives = detail.timeline.directives
  const logTail = detail.supervisor_log_tail

  return (
    <section className="flex h-full min-h-0 flex-col gap-3 overflow-auto p-4" data-testid="mission-detail">
      <header className="space-y-1">
        <h2 className="text-lg font-semibold">{detail.goal_title ?? detail.name}</h2>
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <StateBadge state={detail.state} />
          <span>flags: {detail.flags.length ? detail.flags.join(', ') : 'none'}</span>
          <span>cycle {detail.cycle ?? '-'}</span>
          <span>profile {detail.profile ?? '-'}</span>
          <span>evaluator {detail.evaluator_profile ?? '-'}</span>
        </div>
      </header>

      <div>
        <h3 className="mb-1 text-sm font-medium">Directive timeline</h3>
        {directives.length === 0 ? (
          <p className="text-xs text-muted-foreground">No directives yet.</p>
        ) : (
          <ol className="space-y-1 text-xs" data-testid="mission-timeline">
            {directives.map(directive => (
              <li className="flex gap-2" data-testid={`mission-directive-${directive.number}`} key={directive.number}>
                <span className="font-mono">{String(directive.number).padStart(4, '0')}</span>
                <span className="font-medium">{directive.verdict ?? '-'}</span>
                <span>cycle {directive.cycle ?? '-'}</span>
                <span className="truncate">{directive.title}</span>
              </li>
            ))}
          </ol>
        )}
      </div>

      <div className="min-h-0">
        <h3 className="mb-1 text-sm font-medium">Supervisor log tail</h3>
        <pre
          className="max-h-64 overflow-auto rounded-md bg-muted/40 p-2 text-xs leading-relaxed"
          data-testid="mission-log-tail"
        >
          {logTail.length ? logTail.join('\n') : 'No supervisor log yet.'}
        </pre>
      </div>
    </section>
  )
}

export function MissionsView() {
  const { t } = useI18n()
  const [rows, setRows] = useState<MissionRow[] | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<MissionDetail | null>(null)
  const [detailError, setDetailError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false

    const load = async () => {
      try {
        const response = await listMissions()

        if (cancelled) {
          return
        }

        setRows(response.missions)
        setListError(null)
        setSelectedId(previous => previous ?? response.missions[0]?.id ?? null)
      } catch (err) {
        if (!cancelled) {
          setListError(errorText(err))
        }
      }
    }

    void load()
    const interval = window.setInterval(() => void load(), MISSIONS_POLL_MS)

    return () => {
      cancelled = true
      window.clearInterval(interval)
    }
  }, [])

  useEffect(() => {
    if (!selectedId) {
      setDetail(null)

      return
    }

    let cancelled = false

    setDetail(previous => (previous && previous.id === selectedId ? previous : null))

    const load = async () => {
      try {
        const next = await getMission(selectedId)

        if (cancelled) {
          return
        }

        setDetail(next)
        setDetailError(null)
      } catch (err) {
        if (!cancelled) {
          setDetailError(errorText(err))
        }
      }
    }

    void load()
    const interval = window.setInterval(() => void load(), MISSIONS_POLL_MS)

    return () => {
      cancelled = true
      window.clearInterval(interval)
    }
  }, [selectedId])

  const selectedRow = rows?.find(row => row.id === selectedId) ?? null

  return (
    <section className="flex h-full min-h-0 flex-col" data-testid="missions-view">
      <header className="flex items-center justify-between border-b px-4 py-2">
        <h1 className="text-base font-semibold">{t.sidebar.nav.missions ?? 'Missions'}</h1>
      </header>

      {listError && (
        <p className="px-4 py-2 text-xs text-red-600" data-testid="missions-list-error">
          Missions unavailable: {listError}
        </p>
      )}

      <div className="flex min-h-0 flex-1">
        <nav
          aria-label="Missions"
          className="w-80 shrink-0 overflow-auto border-r p-2"
          data-testid="missions-list"
        >
          {rows === null && !listError && <p className="p-2 text-xs text-muted-foreground">Loading missions…</p>}
          {rows !== null && rows.length === 0 && (
            <p className="p-2 text-xs text-muted-foreground">No missions found.</p>
          )}
          {rows?.map(row => (
            <MissionRowButton
              key={row.id}
              onSelect={setSelectedId}
              row={row}
              selected={row.id === selectedId}
            />
          ))}
        </nav>

        <div className="min-w-0 flex-1">
          {detailError && (
            <p className="p-4 text-xs text-red-600" data-testid="mission-detail-error">
              Mission detail unavailable: {detailError}
            </p>
          )}
          {detail ? (
            <MissionDetailPanel detail={detail} />
          ) : selectedRow ? (
            <p className="p-4 text-xs text-muted-foreground">Loading mission detail…</p>
          ) : (
            <p className="p-4 text-xs text-muted-foreground">
              Select a mission to see its timeline and supervisor log tail.
            </p>
          )}
        </div>
      </div>
    </section>
  )
}
