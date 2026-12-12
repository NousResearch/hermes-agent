// OSC 7501 Program Status Protocol (https://www.superlogical.com/rex/docs/build/program-status):
// the TUI's twin of hermes_cli/terminal_notify.py::program_status_sequence. Terminals that track it
// show which Hermes tab is working, waiting on the user, finished or failed.
import { createHash } from 'node:crypto'

import type { ConnectionOperationTarget } from '@hermes/shared/gateway-events'
import { atom } from 'nanostores'

import type { OverlayState } from '../app/interfaces.js'
import type { SubagentProgress } from '../types.js'

export type ProgramState = 'blocked' | 'done' | 'error' | 'idle' | 'working'
export type BlockedKind = 'auth' | 'permission' | 'question'
// How a turn ended; an error keeps its reason so the terminal can say why, as the classic CLI does.
export type TurnOutcome = { msg?: string; state: 'done' | 'error' | 'idle' } | null

const MSG_LIMIT_BYTES = 2048
const TITLE_LIMIT_BYTES = 192
// One id segment as the spec allows it; a helper id outside this is hashed (hermes_cli/terminal_notify.py agrees).
const RECORD_ID = /^[A-Za-z0-9_.+-]{1,32}$/
// The spec discards a whole report whose decoded msg carries C0, DEL or C1 controls.
// eslint-disable-next-line no-control-regex
const MSG_CONTROLS = /[\u0000-\u001f\u007f-\u009f]+/g

// null until the first successful config read, so an opted-out user never sees a startup report.
export const $programStatusEnabled = atom<boolean | null>(null)
// How the last turn ended (message.complete / error set it, message.start clears it); shown once busy drops.
export const $turnOutcome = atom<TurnOutcome>(null)

// `state=clear` with no id removes every record this program left on the terminal.
export const PROGRAM_STATUS_CLEAR = '\x1b]7501;state=clear\x1b\\'

let reported = false

export const markProgramStatusReported = (): void => {
  reported = true
}

// Quit: idle/done/error outlive the process under the spec, so without a clear a pane back at its
// shell keeps listing Hermes as an agent. Runs from process.on('exit'): synchronous, never throws.
export function clearProgramStatus(write: (seq: string) => void): boolean {
  if (!reported) {
    return false
  }

  reported = false

  try {
    write(PROGRAM_STATUS_CLEAR)

    return true
  } catch {
    return false
  }
}

// A cancelled turn reports idle (the spec's rule for user interrupts); a reply-less failure is error.
export function completionOutcome(
  interrupted: boolean,
  payload: { error?: unknown; partial?: unknown; status?: unknown; text?: unknown }
): TurnOutcome {
  // The backend's own verdict too: a voice barge-in interrupts without the TUI's local flag.
  if (interrupted || payload.status === 'interrupted') {
    return { state: 'idle' }
  }

  if (payload.status === 'error' && !payload.partial) {
    // The shared gateway's frame carries the failure as its text (no partial = no answer in it).
    return errorOutcome(payload.error || payload.text)
  }

  return { state: 'done' }
}

// `done` never carries a msg (never the reply); `error` carries the failure when there is one.
export const errorOutcome = (reason: unknown): TurnOutcome =>
  typeof reason === 'string' && reason.trim() ? { msg: reason, state: 'error' } : { state: 'error' }

// One line of printable text, cut to the spec's decoded byte cap without splitting a code point.
function cleanLine(text: string, limit: number): string {
  const line = text.replace(MSG_CONTROLS, ' ').split(/\s+/).filter(Boolean).join(' ')
  const bytes = Buffer.from(line, 'utf8').subarray(0, limit)

  return new TextDecoder('utf-8', { fatal: false }).decode(bytes).replace(/\uFFFD$/, '')
}

const base64 = (text: string) => Buffer.from(text, 'utf8').toString('base64')

// A helper's record id: its own id when the spec accepts it, else a stable digest of it.
export const programStatusId = (raw: string): string =>
  RECORD_ID.test(raw) ? raw : createHash('sha256').update(raw, 'utf8').digest('hex').slice(0, 16)

// `record` reports a child record (a delegated helper) instead of Hermes's root record.
export function encodeProgramStatus(
  state: ProgramState,
  kind?: BlockedKind,
  msg = '',
  record?: { id: string; title?: string }
): string {
  const pairs = [`state=${state}`]

  if (record) {
    pairs.push(`id=${programStatusId(record.id)}`)
  }

  pairs.push('app=hermes')

  if (state === 'blocked' && kind) {
    pairs.push(`kind=${kind}`)
  }

  const title = cleanLine(record?.title ?? '', TITLE_LIMIT_BYTES)

  if (title) {
    pairs.push(`title=${base64(title)}`)
  }

  const line = cleanLine(msg, MSG_LIMIT_BYTES)

  if (line) {
    pairs.push(`msg=${base64(line)}`)
  }

  return `\x1b]7501;${pairs.join(':')}\x1b\\`
}

// Removes one helper's record (and any below it) and leaves the rest.
export const encodeProgramStatusClear = (id: string): string => `\x1b]7501;state=clear:id=${programStatusId(id)}\x1b\\`

// The helpers the live agents panel counts, as record id -> the report for each. A helper runs
// on after its parent's turn ends, so without these the terminal would show Hermes as done.
export function helperStatusReports(roster: readonly SubagentProgress[]): Map<string, string> {
  const reports = new Map<string, string>()

  for (const helper of roster) {
    if (helper.status === 'running' || helper.status === 'queued') {
      reports.set(helper.id, encodeProgramStatus('working', undefined, '', { id: helper.id, title: helper.goal }))
    }
  }

  return reports
}

const BLOCKING: readonly [keyof OverlayState, BlockedKind][] = [
  ['approval', 'permission'],
  ['clarify', 'question'],
  ['confirm', 'question'],
  ['sudo', 'auth'],
  ['secret', 'auth'],
  ['vaultUnlock', 'auth'],
  ['vaultCode', 'auth'],
  ['vaultSaveLogin', 'auth']
]

const RESOLVED = new Set(['connected', 'not_connected', 'skipped'])

// A connection card waits on the user only for a row still unresolved and not mid-authorize
// (initiated without a link yet = the backend minting it); answered or working rows are not blocking.
export const connectionNeedsUser = (targets: readonly ConnectionOperationTarget[] | undefined): boolean =>
  (targets ?? []).some(
    target => !RESOLVED.has(target.state) && !(target.state === 'initiated' && !target.connect_url)
  )

// Why the user is needed, as the classic CLI says it: the command to approve, or the open question.
const blockedMessage = (overlay: OverlayState): string | undefined => {
  if (overlay.approval) {
    return overlay.approval.command
  }

  if (overlay.clarify) {
    const answered = overlay.clarify.answers ?? {}

    return overlay.clarify.questions.find(q => !(q.qid in answered))?.question
  }

  return overlay.confirm?.title
}

export function deriveProgramStatus(
  busy: boolean,
  overlay: OverlayState,
  outcome: TurnOutcome,
  connectionTargets?: readonly ConnectionOperationTarget[]
): { kind?: BlockedKind; msg?: string; state: ProgramState } {
  const blocked =
    BLOCKING.find(([key]) => Boolean(overlay[key])) ??
    (overlay.connection && connectionNeedsUser(connectionTargets) ? (['connection', 'auth'] as const) : undefined)

  if (blocked) {
    const msg = blockedMessage(overlay)

    return msg ? { kind: blocked[1], msg, state: 'blocked' } : { kind: blocked[1], state: 'blocked' }
  }

  if (busy) {
    return { state: 'working' }
  }

  return outcome?.msg ? { msg: outcome.msg, state: outcome.state } : { state: outcome?.state ?? 'idle' }
}
