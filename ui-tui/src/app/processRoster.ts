import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useMemo } from 'react'

import { $uiState } from './uiStore.js'

// Background `terminal(background=true)` processes owned by this session, as the
// gateway's `process.list` reports them. Session-local presentation only.
// The shared gateway owner answers `started_epoch` + `output_tail`; a standalone
// sidecar answers the registry's `list_sessions` row (`uptime_seconds` + `output_preview`).

export interface ProcessEntry {
  session_id: string
  command?: string
  status?: string
  started_epoch?: number | null
  uptime_seconds?: number | null
  exit_code?: number | null
  exited_at?: number | null
  completion_reason?: string | null
  output_preview?: string
  ports?: number[] | null
  output_tail?: string | null
}

export interface ProcessRow {
  command: string
  /** Latest non-empty output line while running; the exit verdict once finished. */
  detail: string
  elapsedSeconds: number
  id: string
  /** TCP ports the running process tree listens on (`:5173`), so the dev server's URL is on the row. */
  ports: number[]
  /** Seconds since exit; 0 while running. */
  sinceExitSeconds: number
  status: 'done' | 'failed' | 'killed' | 'lost' | 'running'
}

/** A finished process stays on the dock long enough to read its exit line, then
 * leaves; the completion notification in the transcript is the durable record. */
export const PROCESS_RETAIN_SECONDS = 60

/** 'starting' only means "just spawned, nothing printed yet": a daemon whose output goes
 * to a file never prints, so past this window a silent live process reads as running,
 * matching what `process_manage(action='list')` reports. */
export const PROCESS_STARTING_GRACE_SECONDS = 10

export const $processSnapshot = atom<{ sid: string | null; processes: ProcessEntry[] }>({ sid: null, processes: [] })

export function applyProcessSnapshot(sid: string | null, processes: ProcessEntry[] = []) {
  const previous = $processSnapshot.get()

  if (previous.sid !== sid || JSON.stringify(previous.processes) !== JSON.stringify(processes)) {
    $processSnapshot.set({ sid, processes })
  }
}

const REASON_STATUS: Record<string, ProcessRow['status']> = { killed: 'killed', lost: 'lost' }

export const processStatus = (entry: ProcessEntry): ProcessRow['status'] => {
  if (entry.status !== 'exited') {
    return 'running'
  }

  return REASON_STATUS[entry.completion_reason ?? ''] ?? (entry.exit_code ? 'failed' : 'done')
}

const lastOutputLine = (preview: null | string | undefined): string => {
  // A progress bar redraws with \r, so the latest update is after the last \r, not the last \n.
  for (const line of (preview ?? '').split(/[\r\n]/).reverse()) {
    const text = line.replace(/\s+/g, ' ').trim()

    if (text) {
      return text
    }
  }

  return ''
}

export const processVerdict = (row: ProcessRow, exitCode: number | null | undefined): string => {
  if (row.status === 'running') {
    const ports = row.ports.map(port => `:${port}`).join(' ')
    const quiet = row.elapsedSeconds < PROCESS_STARTING_GRACE_SECONDS ? 'starting' : 'running'
    const activity = row.detail ? `last: ${row.detail}` : quiet

    return ports ? `${ports} · ${activity}` : activity
  }

  const verdict = row.status === 'killed' || row.status === 'lost' ? row.status : `exit ${exitCode ?? '?'}`

  return `${verdict} · ${row.sinceExitSeconds}s ago`
}

/** Seconds the process has run (until its exit once finished). `started_epoch` ticks with
 * `nowMs` between polls; `uptime_seconds` is a server-side reading taken at poll time. */
const elapsedSeconds = (entry: ProcessEntry, nowS: number, exitedAt: number, sinceExitSeconds: number): number => {
  if (entry.started_epoch != null) {
    return Math.max(0, Math.floor((exitedAt || nowS) - entry.started_epoch))
  }

  return Math.max(0, entry.uptime_seconds ?? 0) - sinceExitSeconds
}

/** Running processes first (longest running first), then recently exited ones
 * newest-exit first; exits older than the retention window are dropped. */
export const buildProcessRows = (processes: readonly ProcessEntry[], nowMs: number): ProcessRow[] => {
  const nowS = nowMs / 1000
  const rows: ProcessRow[] = []

  for (const entry of processes) {
    const status = processStatus(entry)
    const exitedAt = status === 'running' ? 0 : (entry.exited_at ?? 0)
    const sinceExitSeconds = exitedAt ? Math.max(0, Math.floor(nowS - exitedAt)) : 0

    if (status !== 'running' && (!exitedAt || sinceExitSeconds > PROCESS_RETAIN_SECONDS)) {
      continue
    }

    const row: ProcessRow = {
      command: (entry.command ?? '').replace(/\s+/g, ' ').trim() || 'background process',
      detail: lastOutputLine(entry.output_tail ?? entry.output_preview),
      elapsedSeconds: elapsedSeconds(entry, nowS, exitedAt, sinceExitSeconds),
      id: entry.session_id,
      ports: status === 'running' ? (entry.ports ?? []) : [],
      sinceExitSeconds,
      status
    }

    row.detail = processVerdict(row, entry.exit_code)
    rows.push(row)
  }

  return rows.sort((a, b) =>
    (a.status === 'running') !== (b.status === 'running')
      ? a.status === 'running'
        ? -1
        : 1
      : a.status === 'running'
        ? b.elapsedSeconds - a.elapsedSeconds
        : a.sinceExitSeconds - b.sinceExitSeconds
  )
}

export function useProcessRows(nowMs: number): ProcessRow[] {
  const snapshot = useStore($processSnapshot)
  const { sid } = useStore($uiState)

  return useMemo(() => buildProcessRows(snapshot.sid === sid ? snapshot.processes : [], nowMs), [snapshot, sid, nowMs])
}
