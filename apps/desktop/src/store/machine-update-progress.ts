/**
 * Following each machine's update after it starts, until that machine proves how it ended.
 *
 * One saved run per machine (connection scoped, in this app's storage), so closing Settings,
 * reloading or relaunching loses nothing. Whichever window holds a machine's lock asks that machine
 * how it is doing; the others show what it saved, and one of them takes over when it closes.
 * `lib/machine-update-rules.ts` decides what an answer means.
 */

import { randomUuid } from '@hermes/shared'
import { atom, type ReadableAtom } from 'nanostores'

import { getActionStatus, getUpdateReceipt } from '@/api/system'
import type { UpdateReceiptDetail } from '@/api/system'
import { machineUpdateCopy, machineUpdateView } from '@/app/settings/machine-update-copy'
import type { DesktopRegistryConnection } from '@/global'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { isAuthRejection } from '@/lib/auth-rejection'
import { redactBrowserLogText } from '@/lib/browser-client-log-redaction'
import {
  decideMachineUpdate,
  isLive,
  type MachineUpdatePhase,
  type MachineUpdateRun,
  type MachineUpdateSeen,
  pollDelayMs
} from '@/lib/machine-update-rules'
import { readKey, writeKey } from '@/lib/storage'
import { receiptProvesOutcome } from '@/lib/update-proof'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $machineVersions, refreshMachineVersion } from '@/store/machine-versions'
import { notify } from '@/store/notifications'

import { connectionTargetKey } from '../../electron/connection-target'

type Runs = Readonly<Record<string, MachineUpdateRun>>

const STORAGE_KEY = 'hermes.desktop.machineUpdates.v1'
const ACTION = 'hermes-update'
const LOG_LINES = 200
const ANSWER_TIMEOUT_MS = 20_000
// Two answers further apart than this were not a wait: the computer slept.
const SLEEP_GAP_MS = 60_000
const SAVE_WATCHED_EVERY_MS = 30_000
// An older Hermes looks its version up online each time: every 15th look, so about every 30 s.
const VERSION_EVERY_POLLS = 15
const VERSION_WAIT_MS = 5 * 60_000
const MESSAGE_MAX = 200
// A silence this long shows on the row, so the other windows need to know of it.
const QUIET_MS = 60_000

// The request never left this computer, so no update can have started.
const NEVER_SENT_RE =
  /ECONNREFUSED|ENOTFOUND|EAI_AGAIN|EHOSTUNREACH|EHOSTDOWN|ENETUNREACH|ERR_(?:CONNECTION_REFUSED|NAME_NOT_RESOLVED|ADDRESS_UNREACHABLE|INTERNET_DISCONNECTED)/i

// The machine itself said no. A 5xx can come from a proxy in front of a machine that did start, and
// a 408 is no answer at all: those are asked about.
const HTTP_REFUSAL_RE = /(?:^|Error:\s*)(?:4(?!08)\d\d|501)(?::|\s|$)/

const $runs = atom<Runs>({})
const $messages = atom<Readonly<Record<string, string>>>({})

export const $machineUpdateRuns: ReadableAtom<Runs> = $runs
/** The machine's own words about a run, by `runId`: why it failed, or the step it left. Kept in
 *  memory only, redacted. */
export const $machineUpdateMessages: ReadableAtom<Readonly<Record<string, string>>> = $messages

// ── Saved runs ──────────────────────────────────────────────────────────────

const PHASES: ReadonlySet<unknown> = new Set<MachineUpdatePhase>([
  'cancelled',
  'done',
  'failed',
  'sign-in',
  'starting',
  'unknown',
  'updating',
  'waiting'
])

const textOrNull = (value: unknown) => value === null || typeof value === 'string'

function isSavedRun(value: unknown): value is MachineUpdateRun {
  const run = value as MachineUpdateRun | null

  return (
    typeof run === 'object' &&
    run !== null &&
    PHASES.has(run.phase) &&
    [run.connectionId, run.runId, run.targetHash].every(text => typeof text === 'string') &&
    [run.actionId, run.borrowedReceipt, run.reason].every(textOrNull) &&
    [run.startedAt, run.observedMs, run.orphanMs, run.silentMs, run.waitingCount].every(Number.isFinite) &&
    [run.accepted, run.owed].every(flag => typeof flag === 'boolean') &&
    (run.step === null || (Number.isInteger(run.step) && run.step >= 1 && run.step <= 5))
  )
}

function readSaved(): Runs {
  try {
    const parsed: unknown = JSON.parse(readKey(STORAGE_KEY) ?? '{}')

    return Object.fromEntries(
      Object.entries(parsed ?? {}).filter((entry): entry is [string, MachineUpdateRun] => isSavedRun(entry[1]))
    )
  } catch {
    return {}
  }
}

const without = <T>(record: Readonly<Record<string, T>>, key: string): Record<string, T> =>
  Object.fromEntries(Object.entries(record).filter(([entry]) => entry !== key))

const withRun = (runs: Runs, id: string, run: MachineUpdateRun | undefined): Runs =>
  run ? { ...runs, [id]: run } : without(runs, id)

/** What another window, or the next launch, needs to know: the ticking counters are saved now and then. */
const savedShape = (run: MachineUpdateRun) =>
  JSON.stringify({
    ...run,
    observedMs: Math.floor(run.observedMs / SAVE_WATCHED_EVERY_MS),
    orphanMs: 0,
    silentMs: run.silentMs >= QUIET_MS
  })

function publish(id: string, run: MachineUpdateRun | undefined): void {
  const previous = $runs.get()[id]

  if (!run || !previous || savedShape(run) !== savedShape(previous)) {
    // Other windows save other machines' runs under the same key: replace only this one.
    writeKey(STORAGE_KEY, JSON.stringify(withRun(readSaved(), id, run)))
  }

  if (previous && previous.runId !== run?.runId) {
    $messages.set(without($messages.get(), previous.runId))
  }

  $runs.set(withRun($runs.get(), id, run))

  if (run && previous?.runId === run.runId && isLive(previous)) {
    announceEnd(run)
  }
}

/** One toast for a result that needs the user, from the window that saw it. Success stays quiet. */
function announceEnd(run: MachineUpdateRun): void {
  if (isLive(run) || run.phase === 'cancelled' || (run.phase === 'done' && !run.owed)) {
    return
  }

  const row = $connectionsRegistry.get()?.connections.find(({ id }) => id === run.connectionId)
  const message = $messages.get()[run.runId]

  notify({
    id: `machine-update:${run.runId}`,
    kind: 'warning',
    message: machineUpdateView(run, machineUpdateCopy(getRuntimeI18nLocale()), { message }).text,
    title: row?.label
  })
}

const runById = (runId: string) => Object.values($runs.get()).find(run => run.runId === runId)

function patch(runId: string, change: Partial<MachineUpdateRun>): void {
  const run = runById(runId)

  if (run) {
    publish(run.connectionId, { ...run, ...change })
  }
}

function sayFor(runId: string, message: null | string | undefined): void {
  const line = redactBrowserLogText(message?.trim().split('\n')[0] ?? '').slice(0, MESSAGE_MAX)

  if (line) {
    $messages.set({ ...$messages.get(), [runId]: line })
  }
}

// ── Which machine a run belongs to ──────────────────────────────────────────

/** A short one-way mark of where a row leads: enough to notice an edit, without saving an address. */
function targetHash(row: DesktopRegistryConnection): string {
  let url = row.url

  try {
    const { origin, pathname } = new URL(row.url ?? '')

    url = origin + pathname
  } catch {
    // Not a URL: hash it as it is.
  }

  let high = 0xdeadbeef
  let low = 0x41c6ce57

  for (const char of connectionTargetKey({ ...row, url })) {
    const code = char.codePointAt(0)!

    high = Math.imul(high ^ code, 2654435761)
    low = Math.imul(low ^ code, 1597334677)
  }

  return (high >>> 0).toString(16) + (low >>> 0).toString(16)
}

/** The run's machine, or undefined once the row was removed or leads elsewhere. */
function rowOf(run: MachineUpdateRun): DesktopRegistryConnection | undefined {
  return $connectionsRegistry
    .get()
    ?.connections.find(row => row.id === run.connectionId && targetHash(row) === run.targetHash)
}

// ── Asking the machine ──────────────────────────────────────────────────────

const wait = (ms: number) => new Promise<void>(resolve => globalThis.setTimeout(resolve, ms))

async function answerInTime<T>(request: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof globalThis.setTimeout> | undefined

  const late = new Promise<never>((_resolve, reject) => {
    timer = globalThis.setTimeout(() => reject(new Error('No answer in time')), ANSWER_TIMEOUT_MS)
  })

  try {
    return await Promise.race([request, late])
  } finally {
    globalThis.clearTimeout(timer)
  }
}

const askStatus = (run: MachineUpdateRun) =>
  answerInTime(
    getActionStatus(
      ACTION,
      LOG_LINES,
      undefined,
      { connectionId: run.connectionId, profile: null },
      run.actionId ?? undefined
    )
  )

/** The full receipt, or null on a Hermes that keeps none (or while it cannot be read). */
const askReceipt = (run: MachineUpdateRun): Promise<null | UpdateReceiptDetail> =>
  answerInTime(getUpdateReceipt({ connectionId: run.connectionId, profile: null })).then(
    ({ receipt }) => receipt,
    () => null
  )

async function look(run: MachineUpdateRun, row: DesktopRegistryConnection, poll: number): Promise<MachineUpdateSeen> {
  try {
    const status = await askStatus(run)
    const receipt = poll % 2 === 0 || !status.running ? await askReceipt(run) : null
    // An older Hermes names no action and forgets it on its own restart: only its version is left to ask.
    const versionDecides =
      !run.actionId && !status.running && status.exit_code === null && poll % VERSION_EVERY_POLLS === 0

    const version = versionDecides ? await refreshMachineVersion(row, { force: true, interactive: true }) : null
    const current = version?.state === 'known' && version.checked ? !version.behind : null

    return { current, kind: 'status', receipt, status }
  } catch (error) {
    return { kind: isAuthRejection(error) ? 'sign-in' : 'unreachable' }
  }
}

/** Keep the machine's words about how the run ended. */
function keepMessage(run: MachineUpdateRun, seen: MachineUpdateSeen): void {
  if (seen.kind !== 'status') {
    return
  }

  if (run.owed) {
    const { followups, user_action: userAction } = seen.status.receipt ?? {}

    sayFor(run.runId, userAction?.reason ?? followups?.[0]?.reason)
  } else if (run.phase === 'failed' && run.actionId && seen.receipt?.action_id === run.actionId) {
    sayFor(run.runId, seen.receipt.stop_reason)
  }
}

// ── Following ───────────────────────────────────────────────────────────────

// Bumped on stop, so a follow that is waiting on an answer ends instead of writing it.
let session = 0
let unsubs: (() => void)[] = []
const following = new Set<string>()
// Runs that ended here whose machine has not yet answered with its new version.
const notSeenCurrent = new Set<string>()
// The followed machines whose lock this window holds: it is the one counting for them.
const leading = new Set<string>()
// Runs this window is sending the start of: their answer comes from `follow`/`fail`/`adopt`.
const sending = new Map<string, { answered: Promise<void>; settle: () => void }>()

/** Hold the machine's lock while following it. Without Web Locks there is one window to speak of. */
async function holdingLock(connectionId: string, work: () => Promise<void>): Promise<void> {
  const locks = typeof navigator === 'undefined' ? undefined : navigator.locks

  await (locks ? locks.request(`hermes:machine-update:${connectionId}`, {}, work) : work())
}

/** The user asked again, and the machine answers that nothing is going on there. */
function foundNothing(run: MachineUpdateRun, seen: MachineUpdateSeen): boolean {
  return (
    seen.kind === 'status' &&
    !seen.status.running &&
    (run.phase === 'unknown' || (isLive(run) && seen.status.receipt?.outcome !== 'running'))
  )
}

/** Nothing is left to follow, so the row shows the machine's version again, with Update if it is
 *  still behind: an update that left no trace must not keep the user from starting one. */
function giveRowBack(run: MachineUpdateRun, row: DesktopRegistryConnection): void {
  publish(run.connectionId, undefined)
  void refreshMachineVersion(row, { force: true, interactive: true })
}

async function followToEnd(connectionId: string, mySession: number): Promise<void> {
  let lastAt: null | number = null
  let runId: string | undefined
  let polls = 0
  let silentPolls = 0

  for (;;) {
    const run = $runs.get()[connectionId]
    const row = run && rowOf(run)

    if (mySession !== session || !run || !row || !isLive(run)) {
      return
    }

    if (run.runId !== runId) {
      ;[runId, lastAt, polls, silentPolls] = [run.runId, null, 0, 0]
    }

    if (!run.accepted) {
      // No one is sending it: the app that was, quit before it heard back.
      await (sending.get(run.runId)?.answered ?? adoptMachineUpdate(run.runId, 'no answer'))

      continue
    }

    const seen = await look(run, row, polls++)
    const now = Date.now()
    const gap = lastAt === null ? 0 : now - lastAt
    const current = $runs.get()[connectionId]

    if (mySession !== session) {
      return
    }

    lastAt = now
    silentPolls = seen.kind === 'unreachable' ? silentPolls + 1 : 0

    // The answer is for the run that asked: a retry, an edit or a removal meanwhile owes it nothing.
    if (current?.runId !== run.runId || !rowOf(current)) {
      continue
    }

    const next = decideMachineUpdate(current, seen, gap > SLEEP_GAP_MS ? 0 : gap)

    if (current.reason === 'recheck' && foundNothing(next, seen)) {
      giveRowBack(next, row)

      return
    }

    keepMessage(next, seen)
    publish(connectionId, next)

    if (isLive(next)) {
      await wait(pollDelayMs(silentPolls))
    }
  }
}

function follow(connectionId: string): void {
  if (following.has(connectionId)) {
    return
  }

  const mySession = session

  following.add(connectionId)
  void holdingLock(connectionId, async () => {
    if (mySession === session) {
      leading.add(connectionId)
      await followToEnd(connectionId, mySession)
    }
  }).finally(() => {
    if (mySession === session) {
      leading.delete(connectionId)
      following.delete(connectionId)
      followLiveRuns()
    }
  })
}

function followLiveRuns(): void {
  for (const run of Object.values($runs.get())) {
    if (isLive(run) && rowOf(run)) {
      follow(run.connectionId)
    }
  }
}

/** Ask the machine its version until it is back from the restart that ends its update. */
async function refreshVersionAfter(run: MachineUpdateRun): Promise<void> {
  const mySession = session
  const until = Date.now() + VERSION_WAIT_MS

  for (let attempt = 1; Date.now() < until; attempt++) {
    await wait(pollDelayMs(attempt))
    const row = rowOf(run)

    if (mySession !== session || !row || $runs.get()[run.connectionId]?.runId !== run.runId) {
      return
    }

    if ((await refreshMachineVersion(row, { force: true, interactive: true })).state === 'known') {
      return
    }
  }
}

/** Every window keeps its own copy of the machines' versions, so each refreshes it. */
function onRunsChanged(runs: Runs, previous: Runs): void {
  for (const [id, run] of Object.entries(runs)) {
    const before = previous[id]

    if (before?.runId === run.runId && isLive(before) && (run.phase === 'done' || run.phase === 'unknown')) {
      notSeenCurrent.add(run.runId)
      void refreshVersionAfter(run)
    }
  }

  followLiveRuns()
}

function dropRunsWithoutTheirMachine(): void {
  if (!$connectionsRegistry.get()) {
    return
  }

  for (const run of Object.values($runs.get())) {
    if (!rowOf(run)) {
      publish(run.connectionId, undefined)
    }
  }
}

/** An update that never started, or was never confirmed, stops mattering once the machine is up to
 *  date, and "Updated" once a newer update waits. A failure the machine reported stays until it is
 *  retried: the new code can be in, and read as current, without its dependencies. Right after an update the machine can still answer with the version
 *  before it, so what this window saw finish first has to read as current. */
function forgetOutdatedResults(): void {
  for (const run of Object.values($runs.get())) {
    const version = $machineVersions.get()[run.connectionId]

    if (version?.state !== 'known' || !version.checked) {
      continue
    }

    if (!version.behind) {
      notSeenCurrent.delete(run.runId)
    }

    const problemGone = ((run.phase === 'failed' && run.reason !== 'exit') || run.phase === 'unknown') && !version.behind
    const newerWaits = run.phase === 'done' && version.behind && !notSeenCurrent.has(run.runId)

    if (problemGone || newerWaits) {
      publish(run.connectionId, undefined)
    }
  }
}

function onStorage(event: StorageEvent): void {
  if (event.key !== STORAGE_KEY) {
    return
  }

  const mine = $runs.get()

  $runs.set(
    Object.fromEntries(
      Object.entries(readSaved()).map(([id, run]) => [
        id,
        leading.has(id) && mine[id]?.runId === run.runId ? mine[id] : run
      ])
    )
  )
}

/** Pick up every saved run, and keep following as machines and runs change. Idempotent. */
export function startMachineUpdateFollowing(): void {
  if (unsubs.length) {
    return
  }

  $runs.set(readSaved())
  window.addEventListener('storage', onStorage)
  unsubs = [
    () => window.removeEventListener('storage', onStorage),
    $runs.listen(onRunsChanged),
    $machineVersions.listen(forgetOutdatedResults),
    $connectionsRegistry.subscribe(() => {
      dropRunsWithoutTheirMachine()
      followLiveRuns()
    })
  ]
}

export function stopMachineUpdateFollowing(): void {
  session++
  unsubs.forEach(unsub => unsub())
  unsubs = []
  following.clear()
  leading.clear()
  notSeenCurrent.clear()
  sending.forEach(({ settle }) => settle())
  sending.clear()
  $runs.set({})
  $messages.set({})
}

/** Whether this machine's update is under way (another must not be started). */
export function isMachineUpdating(connectionId: string): boolean {
  const run = $runs.get()[connectionId]

  return run !== undefined && isLive(run)
}

// ── Starting and ending a run ───────────────────────────────────────────────

/** Show the machine as starting, before it is asked to. Replaces any earlier run of it. */
export function beginMachineUpdate(row: DesktopRegistryConnection): string {
  const runId = randomUuid()
  let settle = () => undefined as void

  startMachineUpdateFollowing()
  sending.set(runId, { answered: new Promise<void>(resolve => (settle = resolve)), settle: () => settle() })
  publish(row.id, {
    accepted: false,
    actionId: null,
    borrowedReceipt: null,
    connectionId: row.id,
    observedMs: 0,
    orphanMs: 0,
    owed: false,
    phase: 'starting',
    reason: null,
    runId,
    silentMs: 0,
    startedAt: Date.now(),
    step: null,
    targetHash: targetHash(row),
    waitingCount: 0
  })

  return runId
}

function answered(runId: string, change: Partial<MachineUpdateRun>): void {
  patch(runId, change)
  sending.get(runId)?.settle()
  sending.delete(runId)
}

/** The machine accepted: follow the run it named (null on an older Hermes, which names none). */
export function followMachineUpdate(runId: string, { actionId }: { actionId: null | string }): void {
  answered(runId, { accepted: true, actionId, phase: 'starting', reason: null })
}

export function failMachineUpdate(runId: string, reason: 'not-sent' | 'refused', message: string): void {
  sayFor(runId, message)
  answered(runId, { phase: 'failed', reason })
}

/** The start came back as an error. It may still have reached the machine, so ask what is running
 *  there before calling it failed. */
export async function adoptMachineUpdate(runId: string, error: string): Promise<void> {
  const run = runById(runId)

  if (!run) {
    return
  }

  if (isAuthRejection(error)) {
    return answered(runId, { phase: 'sign-in' })
  }

  if (NEVER_SENT_RE.test(error)) {
    return failMachineUpdate(runId, 'not-sent', error)
  }

  if (HTTP_REFUSAL_RE.test(error)) {
    return failMachineUpdate(runId, 'refused', error)
  }

  const row = rowOf(run)
  const status = await askStatus(run).catch(() => null)
  const started = status && (status.running || receiptProvesOutcome(status, run.startedAt, undefined))
  const actionId = status?.action_id ?? status?.receipt?.action_id

  if (started && actionId) {
    followMachineUpdate(runId, { actionId })
  } else if (status && !status.running && run.reason === 'recheck' && row) {
    giveRowBack(run, row)
    answered(runId, {})
  } else {
    answered(runId, { phase: 'unknown', reason: 'timeout' })
  }
}

/** Forget a run that never belonged to the machine the row now leads to. */
export function dropMachineUpdate(runId: string): void {
  const run = runById(runId)

  if (run) {
    publish(run.connectionId, undefined)
  }

  answered(runId, {})
}

/** Look at the same run again, with its patience restored, except for an update nothing is behind. */
export function checkMachineUpdateAgain(connectionId: string): void {
  const run = $runs.get()[connectionId]

  if (run) {
    patch(run.runId, { observedMs: 0, phase: 'starting', reason: 'recheck', silentMs: 0 })
  }
}

/** Forget the results the user has read; a failed or unconfirmed one stays until it is dealt with. */
export function clearSettledMachineUpdates(): void {
  for (const run of Object.values($runs.get())) {
    if (run.phase === 'cancelled' || run.phase === 'done' || run.phase === 'sign-in') {
      publish(run.connectionId, undefined)
    }
  }
}
