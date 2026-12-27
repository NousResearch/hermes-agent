import { useEffect, useState } from 'react'

import {
  getMission,
  getMissionSessions,
  getMissionTranscript,
  listMissions,
  pauseMission,
  postMissionEscalation,
  postMissionInbox,
  resumeMission,
  sleepMission,
  startMission,
  wakeMission
} from '@/api/missions'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import type { MissionDetail, MissionRow, MissionSession, MissionTranscriptMessage } from '@/types/missions'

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
        (state === 'running' || state === 'completed') && 'bg-ds-success/15 text-ds-success',
        (state === 'escalated' || state === 'paused') && 'bg-ds-warning/15 text-ds-warning',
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

function InboxComposer({ missionId, onSubmitted }: { missionId: string; onSubmitted: () => void }) {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const submit = async () => {
    const trimmed = text.trim()

    if (!trimmed || busy) {
      return
    }

    setBusy(true)
    setError(null)

    try {
      await postMissionInbox(missionId, trimmed)
      setText('')
      onSubmitted()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-1">
      <textarea
        className="min-h-16 w-full rounded-md border bg-background p-2 text-xs"
        data-testid="mission-inbox-input"
        onChange={event => setText(event.target.value)}
        placeholder="Steer the mission (appended to INBOX.md)…"
        value={text}
      />
      <div className="flex items-center gap-2">
        <button
          className="rounded-md bg-primary px-2 py-1 text-xs font-medium text-primary-foreground disabled:opacity-50"
          data-testid="mission-inbox-submit"
          disabled={busy || !text.trim()}
          onClick={() => void submit()}
          type="button"
        >
          {busy ? 'Sending…' : 'Add INBOX entry'}
        </button>
        {error && (
          <span className="text-xs text-ds-danger" data-testid="mission-inbox-error">
            {error}
          </span>
        )}
      </div>
    </div>
  )
}

function EscalationPanel({ detail, onResolved }: { detail: MissionDetail; onResolved: () => void }) {
  const [answer, setAnswer] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [lastDecision, setLastDecision] = useState<string | null>(null)

  const decide = async (decision: 'approve' | 'deny') => {
    if (busy) {
      return
    }

    setBusy(true)
    setError(null)

    try {
      const trimmed = answer.trim()
      await postMissionEscalation(detail.id, decision, trimmed ? trimmed : null)
      setLastDecision(decision)
      setAnswer('')
      onResolved()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div
      className="space-y-2 rounded-md border border-ds-warning/40 bg-ds-warning/5 p-2"
      data-testid="mission-escalation-panel"
    >
      <h3 className="text-sm font-medium">Escalation</h3>
      <pre
        className="max-h-40 overflow-auto whitespace-pre-wrap text-xs"
        data-testid="mission-escalation-text"
      >
        {detail.escalation.text ?? 'Escalation requested.'}
      </pre>
      <textarea
        className="min-h-12 w-full rounded-md border bg-background p-2 text-xs"
        data-testid="mission-escalation-answer"
        onChange={event => setAnswer(event.target.value)}
        placeholder="Optional answer to the evaluator…"
        value={answer}
      />
      <div className="flex flex-wrap items-center gap-2">
        <button
          className="rounded-md bg-primary px-2 py-1 text-xs font-medium text-primary-foreground disabled:opacity-50"
          data-testid="mission-escalation-approve"
          disabled={busy}
          onClick={() => void decide('approve')}
          type="button"
        >
          Approve
        </button>
        <button
          className="rounded-md border px-2 py-1 text-xs font-medium disabled:opacity-50"
          data-testid="mission-escalation-deny"
          disabled={busy}
          onClick={() => void decide('deny')}
          type="button"
        >
          Deny
        </button>
        {lastDecision && (
          <span className="text-xs" data-testid="mission-escalation-last">
            last decision: {lastDecision}
          </span>
        )}
        {error && (
          <span className="text-xs text-ds-danger" data-testid="mission-escalation-error">
            {error}
          </span>
        )}
      </div>
    </div>
  )
}

function SessionsPanel({ missionId, refreshKey }: { missionId: string; refreshKey: number }) {
  const [sessions, setSessions] = useState<MissionSession[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [openSession, setOpenSession] = useState<MissionSession | null>(null)
  const [messages, setMessages] = useState<MissionTranscriptMessage[] | null>(null)
  const [found, setFound] = useState<boolean | null>(null)
  const [transcriptError, setTranscriptError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false

    const load = async () => {
      try {
        const response = await getMissionSessions(missionId)

        if (!cancelled) {
          setSessions(response.sessions)
          setError(null)
        }
      } catch (err) {
        if (!cancelled) {
          setError(errorText(err))
        }
      }
    }

    void load()
    const interval = window.setInterval(() => void load(), MISSIONS_POLL_MS)

    return () => {
      cancelled = true
      window.clearInterval(interval)
    }
  }, [missionId, refreshKey])

  useEffect(() => {
    if (!openSession) {
      setMessages(null)
      setFound(null)
      setTranscriptError(null)

      return
    }

    let cancelled = false

    const load = async () => {
      try {
        const response = await getMissionTranscript(missionId, openSession.session_id)

        if (!cancelled) {
          setMessages(response.messages)
          setFound(response.found)
          setTranscriptError(null)
        }
      } catch (err) {
        if (!cancelled) {
          setMessages([])
          setTranscriptError(errorText(err))
        }
      }
    }

    void load()

    return () => {
      cancelled = true
    }
  }, [missionId, openSession])

  return (
    <div className="space-y-1" data-testid="mission-sessions">
      <h3 className="text-sm font-medium">Sessions</h3>
      {error && (
        <p className="text-xs text-ds-danger" data-testid="mission-sessions-error">
          {error}
        </p>
      )}
      {sessions === null && !error && <p className="text-xs text-muted-foreground">Loading sessions…</p>}
      {sessions !== null && sessions.length === 0 && (
        <p className="text-xs text-muted-foreground">No sessions recorded yet.</p>
      )}
      <ul className="space-y-1 text-xs">
        {sessions?.map(session => (
          <li
            className="flex flex-wrap items-center gap-2"
            data-testid={`mission-session-${session.role}-${session.session_id}`}
            key={`${session.role}:${session.session_id}`}
          >
            <span className="font-medium">{session.role}</span>
            <span className="font-mono">{session.session_id}</span>
            <span>{session.title ?? '(untitled)'}</span>
            {session.archived ? <span className="text-muted-foreground">archived</span> : null}
            <button
              className="rounded-md border px-1.5 py-0.5"
              data-testid={`mission-session-open-${session.role}-${session.session_id}`}
              onClick={() => setOpenSession(session)}
              type="button"
            >
              Open transcript
            </button>
          </li>
        ))}
      </ul>
      {openSession && (
        <div className="rounded-md border bg-muted/30 p-2" data-testid="mission-transcript">
          <div className="mb-1 flex items-center justify-between gap-2">
            <span className="text-xs font-medium">
              Transcript — {openSession.role} {openSession.session_id}
            </span>
            <button
              className="rounded-md border px-1.5 py-0.5 text-xs"
              data-testid="mission-transcript-close"
              onClick={() => setOpenSession(null)}
              type="button"
            >
              Close
            </button>
          </div>
          {transcriptError && <p className="text-xs text-ds-danger">{transcriptError}</p>}
          {messages === null && !transcriptError && (
            <p className="text-xs text-muted-foreground">Loading transcript…</p>
          )}
          {messages !== null && found === false && (
            <p className="text-xs text-muted-foreground">Session store row not found.</p>
          )}
          {messages !== null && messages.length === 0 && found !== false && !transcriptError && (
            <p className="text-xs text-muted-foreground">No messages.</p>
          )}
          <ol className="max-h-64 space-y-1 overflow-auto">
            {messages?.map((message, index) => (
              <li data-testid={`mission-transcript-message-${index}`} key={index}>
                <span className="font-mono text-[10px] uppercase">{message.role ?? 'message'}</span>
                <pre className="whitespace-pre-wrap text-xs">
                  {typeof message.content === 'string' ? message.content : JSON.stringify(message.content)}
                </pre>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  )
}


/** C29 state matrix: which controls are available for a mission state. */
export function controlAvailability(state: string): {
  start: boolean
  pause: boolean
  resume: boolean
  sleep: boolean
  wake: boolean
} {
  switch (state) {
    case 'running':
    case 'evaluating':
      return { start: false, pause: true, resume: false, sleep: true, wake: false }
    case 'paused':
      return { start: false, pause: false, resume: true, sleep: true, wake: false }
    case 'escalated':
      return { start: false, pause: false, resume: false, sleep: true, wake: false }
    case 'sleeping':
      return { start: true, pause: false, resume: false, sleep: false, wake: true }
    case 'idle':
      return { start: true, pause: false, resume: false, sleep: true, wake: false }
    default:
      return { start: false, pause: false, resume: false, sleep: false, wake: false }
  }
}

function MissionControls({ detail, onChanged }: { detail: MissionDetail; onChanged: () => void }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [confirming, setConfirming] = useState(false)
  const [token, setToken] = useState('')
  const available = controlAvailability(detail.state)

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true)
    setError(null)
    try {
      await action()
      onChanged()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-2" data-testid="mission-controls">
      <button
        type="button"
        data-testid="mission-control-start"
        disabled={busy || !available.start}
        onClick={() => void run(() => startMission(detail.id))}
      >
        {t.missions.controls.start}
      </button>
      <button
        type="button"
        data-testid="mission-control-pause"
        disabled={busy || !available.pause}
        onClick={() => void run(() => pauseMission(detail.id))}
      >
        {t.missions.controls.pause}
      </button>
      <button
        type="button"
        data-testid="mission-control-sleep"
        disabled={busy || !available.sleep}
        onClick={() => void run(() => sleepMission(detail.id))}
      >
        {t.missions.controls.sleep}
      </button>
      <button
        type="button"
        data-testid="mission-control-wake"
        disabled={busy || !available.wake}
        onClick={() => void run(() => wakeMission(detail.id))}
      >
        {t.missions.controls.wake}
      </button>
      {available.resume && !confirming && (
        <button
          type="button"
          data-testid="mission-control-resume"
          disabled={busy}
          onClick={() => {
            setToken(detail.pause_token ?? '')
            setConfirming(true)
          }}
        >
          {t.missions.controls.resume}
        </button>
      )}
      {available.resume && confirming && (
        <span className="flex items-center gap-2" data-testid="mission-resume-confirm">
          <label className="text-xs">
            {t.missions.controls.resumeToken}{' '}
            <input
              data-testid="mission-resume-token"
              className="rounded border px-1 font-mono text-xs"
              value={token}
              onChange={event => setToken(event.target.value)}
            />
          </label>
          <button
            type="button"
            data-testid="mission-resume-confirm-button"
            disabled={busy || !token.trim()}
            onClick={() =>
              void run(async () => {
                await resumeMission(detail.id, token.trim())
                setConfirming(false)
              })
            }
          >
            {t.missions.controls.confirmResume}
          </button>
          <button
            type="button"
            data-testid="mission-resume-cancel"
            disabled={busy}
            onClick={() => setConfirming(false)}
          >
            {t.missions.controls.cancel}
          </button>
        </span>
      )}
      {error && (
        <span className="text-xs text-destructive" data-testid="mission-controls-error">
          {error}
        </span>
      )}
    </div>
  )
}

function MissionDetailPanel({
  detail,
  refreshKey,
  onRefresh
}: {
  detail: MissionDetail
  refreshKey: number
  onRefresh: () => void
}) {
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
        <MissionControls detail={detail} onChanged={onRefresh} />
      </header>

      {detail.escalation.present && <EscalationPanel detail={detail} onResolved={onRefresh} />}

      <div>
        <h3 className="mb-1 text-sm font-medium">INBOX</h3>
        {detail.inbox.length === 0 ? (
          <p className="mb-1 text-xs text-muted-foreground">No INBOX entries yet.</p>
        ) : (
          <ul className="mb-2 space-y-1 text-xs" data-testid="mission-inbox-list">
            {detail.inbox.map((entry, index) => (
              <li data-testid={`mission-inbox-entry-${index}`} key={`${entry.timestamp}:${index}`}>
                <span className="font-mono">{entry.timestamp}</span>{' '}
                {entry.role ? <span className="font-medium">{entry.role}: </span> : null}
                <span>{entry.text}</span>
              </li>
            ))}
          </ul>
        )}
        <InboxComposer missionId={detail.id} onSubmitted={onRefresh} />
      </div>

      <SessionsPanel missionId={detail.id} refreshKey={refreshKey} />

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
  const [refreshKey, setRefreshKey] = useState(0)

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
  }, [selectedId, refreshKey])

  const selectedRow = rows?.find(row => row.id === selectedId) ?? null
  const refreshDetail = () => setRefreshKey(previous => previous + 1)

  return (
    <section className="flex h-full min-h-0 flex-col" data-testid="missions-view">
      <header className="flex items-center justify-between border-b px-4 py-2">
        <h1 className="text-base font-semibold">{t.sidebar.nav.missions ?? 'Missions'}</h1>
      </header>

      {listError && (
        <p className="px-4 py-2 text-xs text-ds-danger" data-testid="missions-list-error">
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
            <p className="p-4 text-xs text-ds-danger" data-testid="mission-detail-error">
              Mission detail unavailable: {detailError}
            </p>
          )}
          {detail ? (
            <MissionDetailPanel detail={detail} onRefresh={refreshDetail} refreshKey={refreshKey} />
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
