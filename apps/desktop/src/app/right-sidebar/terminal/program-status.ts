import type { Terminal } from '@xterm/xterm'
import { atom } from 'nanostores'

import { $paneVisible } from '@/components/pane-shell/tree/store'

import { $activeTerminalId, $terminals } from './terminals'

// OSC 7501, the Program Status Protocol (rev 0.4): a program in the shell says
// what it is doing (idle / working / blocked on you / done / error) over the
// pty it already has, instead of the terminal guessing from its screen. Hermes'
// own CLI and TUI emit it; so do other agents and plain scripts. The Desktop
// terminal answers the `?` support query and paints the loudest record on the
// tab, so a shell running an agent says "waiting for you" without being looked at.

export type ProgramState = 'blocked' | 'done' | 'error' | 'idle' | 'working'
export type ProgramBlockedKind = 'auth' | 'permission' | 'question'

export interface ProgramStatusRecord {
  app?: string
  kind?: ProgramBlockedKind
  msg?: string
  progress?: number
  state: ProgramState
  title?: string
}

export type ProgramStatusReport =
  | { type: 'query' }
  | { id: string; type: 'clear' }
  | { id: string; record: ProgramStatusRecord; type: 'set' }

/** One terminal's records keyed by id (`''` = root) plus the ids whose finished
 *  or failed result arrived while the tab was out of view. */
export interface TerminalProgramStatus {
  records: Readonly<Record<string, ProgramStatusRecord>>
  unseen: Readonly<Record<string, true>>
}

/** What the tab paints: the loudest record, or nothing when every record is idle. */
export interface ProgramStatusSummary {
  app?: string
  kind?: ProgramBlockedKind
  msg?: string
  progress?: number
  state: Exclude<ProgramState, 'idle'>
}

const STATES = new Set<string>(['blocked', 'done', 'error', 'idle', 'working'])
const KINDS = new Set<string>(['auth', 'permission', 'question'])
// Records one terminal keeps; a new id past this evicts the oldest, so output
// spraying distinct ids (a `cat` of a log full of reports) stays bounded.
export const MAX_RECORDS = 64
// The whole sequence (ESC ] 7501 ; … ST) is at most 4096 bytes.
const MAX_PAYLOAD = 4096 - '\x1b]7501;'.length - '\x1b\\'.length
const ID_SEGMENT = /^[A-Za-z0-9_.+-]{1,32}$/
const APP = /^[\x20-\x7e]{1,32}$/
// A decoded msg/title holding C0, DEL or C1 controls discards the whole report.
const hasControls = (text: string) =>
  Array.from(text).some(char => {
    const code = char.charCodeAt(0)

    return code < 0x20 || (code >= 0x7f && code <= 0x9f)
  })
const QUERY_REPLY = '\x1b]7501;?\x1b\\'

function decodeText(value: string, limit: number): string | null {
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(value)) {
    return null
  }

  try {
    const binary = atob(value.padEnd(Math.ceil(value.length / 4) * 4, '='))

    if (binary.length > limit) {
      return null
    }

    const text = new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(binary, c => c.charCodeAt(0)))

    return hasControls(text) ? null : text
  } catch {
    return null
  }
}

function validId(id: string): boolean {
  const segments = id.split('/')

  return id.length <= 128 && segments.length <= 8 && segments.every(segment => ID_SEGMENT.test(segment))
}

// A malformed pair is skipped; a repeated key keeps its last value.
function parsePairs(payload: string): Map<string, string> {
  const pairs = new Map<string, string>()

  for (const pair of payload.split(':')) {
    const eq = pair.indexOf('=')

    if (eq > 0) {
      pairs.set(pair.slice(0, eq), pair.slice(eq + 1))
    }
  }

  return pairs
}

// Base64 text keys and their decoded byte limits.
const TEXT_KEYS = [
  ['title', 192],
  ['msg', 2048]
] as const

/** The optional keys of a `set` report. Null = one broke a limit, so the whole report goes. */
function parseRecord(state: ProgramState, pairs: Map<string, string>): ProgramStatusRecord | null {
  const record: ProgramStatusRecord = { state }
  const app = pairs.get('app')
  const kind = pairs.get('kind')
  const progress = pairs.get('progress')

  if (app !== undefined && !APP.test(app)) {
    return null
  }

  if (app !== undefined) {
    record.app = app
  }

  // kind only rides on blocked; progress only on working/blocked.
  if (state === 'blocked' && kind && KINDS.has(kind)) {
    record.kind = kind as ProgramBlockedKind
  }

  if ((state === 'working' || state === 'blocked') && progress && /^\d{1,3}$/.test(progress) && +progress <= 100) {
    record.progress = +progress
  }

  for (const [key, limit] of TEXT_KEYS) {
    const raw = pairs.get(key)
    const text = raw === undefined ? undefined : decodeText(raw, limit)

    if (text === null) {
      return null
    }

    if (text !== undefined) {
      record[key] = text
    }
  }

  return record
}

/** Parse an OSC 7501 payload (everything after `7501;`). Null = malformed, ignore it. */
export function parseProgramStatus(payload: string): ProgramStatusReport | null {
  if (payload === '?') {
    return { type: 'query' }
  }

  if (payload.length > MAX_PAYLOAD) {
    return null
  }

  const pairs = parsePairs(payload)
  const state = pairs.get('state') ?? ''
  const id = pairs.get('id') ?? ''

  if ((state !== 'clear' && !STATES.has(state)) || (id && !validId(id))) {
    return null
  }

  if (state === 'clear') {
    return { id, type: 'clear' }
  }

  const record = parseRecord(state as ProgramState, pairs)

  return record ? { id, record, type: 'set' } : null
}

const isUnder = (key: string, id: string) => key === id || key.startsWith(`${id}/`)

/** Apply one report to a terminal's records. `clear` with an id drops it and
 *  everything beneath it (`build` takes `build/tests`, not `builder`); without
 *  one it drops them all. */
export function applyProgramStatus(
  records: Readonly<Record<string, ProgramStatusRecord>>,
  report: Exclude<ProgramStatusReport, { type: 'query' }>
): Record<string, ProgramStatusRecord> {
  if (report.type === 'set') {
    const next = { ...records, [report.id]: report.record }
    const ids = Object.keys(next)

    ids.slice(0, Math.max(0, ids.length - MAX_RECORDS)).forEach(id => delete next[id])

    return next
  }

  return report.id ? Object.fromEntries(Object.entries(records).filter(([key]) => !isUnder(key, report.id))) : {}
}

// Blocked needs the user, a failure outranks running work, finished work is the quietest signal.
const RANK: Record<ProgramState, number> = { blocked: 4, error: 3, working: 2, done: 1, idle: 0 }

/** The record a tab shows: blocked > error > working > done; idle shows nothing.
 *  A record without `app` takes its nearest parent's. Done/error that the user
 *  has already seen fall away, so a finished tab does not stay lit forever. */
export function summarizeProgramStatus(status: TerminalProgramStatus | undefined): ProgramStatusSummary | null {
  if (!status) {
    return null
  }

  let best: [string, ProgramStatusRecord] | null = null

  for (const entry of Object.entries(status.records)) {
    const { state } = entry[1]

    if (state === 'idle' || ((state === 'done' || state === 'error') && !status.unseen[entry[0]])) {
      continue
    }

    if (!best || RANK[state] > RANK[best[1].state]) {
      best = entry
    }
  }

  if (!best) {
    return null
  }

  const [id, record] = best
  let app = record.app

  for (let parent = id; !app && parent; ) {
    parent = parent.includes('/') ? parent.slice(0, parent.lastIndexOf('/')) : ''
    app = status.records[parent]?.app
  }

  return { ...record, app, state: record.state as ProgramStatusSummary['state'] }
}

/** The loudest summary across every terminal tab. */
export function loudestProgramStatus(
  all: Readonly<Record<string, TerminalProgramStatus>>
): ProgramStatusSummary | null {
  let best: ProgramStatusSummary | null = null

  for (const status of Object.values(all)) {
    const summary = summarizeProgramStatus(status)

    if (summary && (!best || RANK[summary.state] > RANK[best.state])) {
      best = summary
    }
  }

  return best
}

/** Per-terminal records, keyed by terminal tab id. */
export const $terminalProgramStatus = atom<Readonly<Record<string, TerminalProgramStatus>>>({})

const isViewing = (id: string) => $activeTerminalId.get() === id && $paneVisible('terminal').get()

function update(id: string, next: (current: TerminalProgramStatus) => TerminalProgramStatus | null): void {
  const all = $terminalProgramStatus.get()
  const result = next(all[id] ?? { records: {}, unseen: {} })
  const copy = { ...all }

  if (result && Object.keys(result.records).length) {
    copy[id] = result
  } else if (id in copy) {
    delete copy[id]
  } else {
    return
  }

  $terminalProgramStatus.set(copy)
}

/** Apply one report. A result that newly arrives while the tab is out of view is
 *  marked unseen for its own id; `replay` (scrollback history re-run on
 *  reconnect) rebuilds records without marking anything new. */
export function reportTerminalProgramStatus(
  id: string,
  report: Exclude<ProgramStatusReport, { type: 'query' }>,
  replay = false
): void {
  update(id, current => {
    const records = applyProgramStatus(current.records, report)
    const unseen = Object.fromEntries(Object.keys(current.unseen).filter(key => key in records).map(key => [key, true]))

    // Replayed history leaves the marks alone: a result nobody has looked at stays new.
    if (report.type === 'set' && !replay) {
      const { state } = report.record

      if (current.records[report.id]?.state !== state) {
        delete unseen[report.id]

        if ((state === 'done' || state === 'error') && !isViewing(id)) {
          unseen[report.id] = true
        }
      }
    }

    return { records, unseen: unseen as Record<string, true> }
  })
}

/** A new shell prompt (OSC 133;A) or a fresh shell: whatever was running has
 *  ended. working/blocked/idle go; done/error stay so a result remains visible. */
export function endTerminalProgramRun(id: string): void {
  update(id, current => ({
    records: Object.fromEntries(
      Object.entries(current.records).filter(([, record]) => record.state === 'done' || record.state === 'error')
    ),
    unseen: current.unseen
  }))
}

function forgetTerminalProgramStatus(id: string): void {
  update(id, () => null)
}

function markActiveSeen(): void {
  const id = $activeTerminalId.get()

  if (id && $paneVisible('terminal').get() && Object.keys($terminalProgramStatus.get()[id]?.unseen ?? {}).length) {
    update(id, current => ({ ...current, unseen: {} }))
  }
}

let seenBound = false

function bindSeen(): void {
  if (seenBound) {
    return
  }

  seenBound = true
  $activeTerminalId.listen(markActiveSeen)
  $paneVisible('terminal').listen(markActiveSeen)
  // A closed or exited tab takes its records with it.
  $terminals.listen(list => {
    const live = new Set(list.map(term => term.id))

    Object.keys($terminalProgramStatus.get())
      .filter(id => !live.has(id))
      .forEach(forgetTerminalProgramStatus)
  })
}

const FOREGROUND_POLL_MS = 1000

const hasLiveRun = (id: string) =>
  Object.values($terminalProgramStatus.get()[id]?.records ?? {}).some(
    record => record.state !== 'done' && record.state !== 'error'
  )

/** Retire a working/blocked/idle report once the program that sent it exits
 *  without clearing (Ctrl+C, a crash), even when the shell emits no OSC 133
 *  prompt marks. After a report, poll whether the shell holds the terminal's
 *  foreground: seeing a job in front and then the shell back means that job
 *  ended. A report sent by the shell itself (never a job in front) is left
 *  alone. `shellForeground` resolving null means the platform cannot tell. */
export function watchReporterExit(id: string, shellForeground: () => Promise<boolean | null>) {
  let timer: ReturnType<typeof setTimeout> | null = null
  let jobSeen = false
  let asking = false
  let disposed = false

  const stop = () => {
    if (timer) {
      clearTimeout(timer)
    }

    timer = null
    jobSeen = false
  }

  const tick = async () => {
    timer = null

    if (disposed || !hasLiveRun(id)) {
      return stop()
    }

    asking = true
    const shellInFront = await shellForeground().catch(() => null)
    asking = false

    if (disposed || shellInFront === null || !hasLiveRun(id)) {
      return stop()
    }

    if (shellInFront && jobSeen) {
      endTerminalProgramRun(id)

      return stop()
    }

    jobSeen ||= !shellInFront
    timer = setTimeout(() => void tick(), FOREGROUND_POLL_MS)
  }

  return {
    dispose: () => {
      disposed = true
      stop()
    },
    reported: () => {
      // One poll per terminal, however many reports arrive while it waits for its answer.
      if (!timer && !asking && !disposed) {
        void tick()
      }
    }
  }
}

export interface ProgramStatusTracking {
  /** Whether output being parsed is replayed history, not the live shell. */
  isReplaying: () => boolean
  /** Writes back to the shell (the support query's answer). */
  reply: (data: string) => void
  /** Whether the shell holds the foreground; null when it cannot tell. */
  shellForeground?: () => Promise<boolean | null>
}

/** Feed one xterm's OSC 7501 reports into the store. It answers the support
 *  query (always with ST: xterm does not expose which terminator the query
 *  used). OSC 133;A (prompt start) ends the run, and so does the reporting
 *  program leaving the foreground. Replayed history rebuilds records without
 *  marking results new. */
export function trackTerminalProgramStatus(
  id: string,
  term: Terminal,
  { isReplaying, reply, shellForeground }: ProgramStatusTracking
): () => void {
  bindSeen()

  const exitWatch = shellForeground ? watchReporterExit(id, shellForeground) : null

  const handlers = [
    term.parser.registerOscHandler(7501, payload => {
      const report = parseProgramStatus(payload)

      if (report?.type === 'query') {
        reply(QUERY_REPLY)
      } else if (report) {
        reportTerminalProgramStatus(id, report, isReplaying())
        exitWatch?.reported()
      }

      return true
    }),
    term.parser.registerOscHandler(133, payload => {
      if (payload === 'A' || payload.startsWith('A;')) {
        endTerminalProgramRun(id)
      }

      return false // observe only
    })
  ]

  return () => {
    handlers.forEach(handler => handler.dispose())
    exitWatch?.dispose()
  }
}
