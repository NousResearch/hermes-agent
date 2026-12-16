/**
 * Opt-in "your call is starting" reminder (WORK-039).
 *
 * Producer: a meeting or calendar plugin backend calls
 * `speech.meetings.call_state.publish_call_state`, which emits
 * `plugin.<id>.meeting.call_state` on the gateway's global event stream. This
 * module listens on the plugin event tap, and when the user opted in for the
 * current gateway + profile, raises ONE local prompt per call. Accepting only
 * opens the Meeting notes dialog: nothing records, joins or installs here.
 *
 * - Off by default; the opt-in is stored per gateway + profile.
 * - One occurrence, one prompt: reports are linked by any shared identity (iCal
 *   UID, join URL, or the plugin's own call id) AND an agreeing `scheduledStart`,
 *   so a calendar entry and the meeting app reporting the same call, one of them
 *   late, prompt once, while next week's occurrence of a recurring call prompts again.
 * - A declined occurrence never prompts again in this window; `ended` retires
 *   its prompt, whichever alias the ending report names.
 * - Events for another profile or another connection are ignored, and a prompt
 *   is retired when the window switches to another owner.
 * - The gateway delivers nothing until the window asks: while opted in, the
 *   active socket holds `meeting.call_reminders.subscribe {profile, enabled}`
 *   for the shown profile, dropped on opt-out or owner switch and re-sent after
 *   a reconnect (the gateway forgets it on disconnect). A gateway without the
 *   method reports `unsupported`, never a live subscription.
 */

import { type GatewayEvent, JsonRpcGatewayError } from '@hermes/shared'
import { atom } from 'nanostores'

import { onGatewayEvent } from '@/contrib/events'
import type { HermesGateway } from '@/hermes'
import { $gateway, activeGatewayConnectionId } from '@/store/gateway'
import { currentMeetOwner, type MeetOwner, meetOwnerKey } from '@/store/meet'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

export const CALL_STATE_EVENT_RE = /^plugin\.([a-z0-9_-]{1,64})\.meeting\.call_state$/
export const REMINDER_OPT_IN_PREFIX = 'hermes.meet.callReminders.v1:'

export type CallState = 'ended' | 'scheduled' | 'started' | 'starting'

export interface CallStateReport {
  source: string
  callId: string
  state: CallState
  title: null | string
  scheduledStart: null | number
  icalUid: null | string
  joinUrl: null | string
  profile: string
}

export interface CallReminder {
  scope: string
  call: string
  title: null | string
  source: string
}

const STATES = new Set<CallState>(['ended', 'scheduled', 'started', 'starting'])

const str = (value: unknown): null | string => (typeof value === 'string' && value.trim() ? value.trim() : null)

/** A well-formed call-state report from a plugin event, else null. The payload's
 *  `source` must be the plugin named in the event type (no spelling a neighbour),
 *  and `profile` must be stated outright: a blank or padded profile matches nobody. */
export function parseCallStateEvent(event: Pick<GatewayEvent, 'payload' | 'type'>): CallStateReport | null {
  const match = CALL_STATE_EVENT_RE.exec(String(event.type))
  const p = event.payload as Record<string, unknown> | undefined

  if (!match || !p || typeof p !== 'object' || p.schema !== 1 || p.source !== match[1]) {
    return null
  }

  const callId = str(p.call_id)
  const profile = typeof p.profile === 'string' && p.profile && p.profile === p.profile.trim() ? p.profile : null
  const state = p.state as CallState

  if (!callId || !profile || !STATES.has(state)) {
    return null
  }

  const start = typeof p.scheduled_start === 'number' && Number.isFinite(p.scheduled_start) ? p.scheduled_start : null

  return {
    source: match[1],
    callId,
    state,
    title: str(p.title),
    scheduledStart: start,
    icalUid: str(p.ical_uid),
    joinUrl: str(p.join_url),
    profile
  }
}

/** The documented publisher sends opaque tokens; a raw http(s) URL from a
 *  hand-rolled publisher is still reduced to host + path. */
function normalizeJoinUrl(raw: string): string {
  if (!/^https?:\/\//i.test(raw)) {
    return raw
  }

  try {
    const url = new URL(raw)

    return `${url.host.toLowerCase()}${url.pathname.replace(/\/+$/, '')}`
  } catch {
    return raw.toLowerCase()
  }
}

/** Every identity a report can be matched on, strongest first. These name the
 *  CALL, not one occurrence of it: a weekly standup keeps its UID and URL. */
export function callIdentities(report: CallStateReport): string[] {
  const ids: string[] = []

  if (report.icalUid) {
    ids.push(`uid:${report.icalUid.toLowerCase()}`)
  }

  if (report.joinUrl) {
    ids.push(`url:${normalizeJoinUrl(report.joinUrl)}`)
  }

  ids.push(`src:${report.source}:${report.callId}`)

  return ids
}

/** One occurrence of a call. Reports join it when they share an identity and
 *  their `scheduledStart` agrees (or one side has none and it is still open). */
interface CallOccurrence {
  key: string
  ids: Set<string>
  start: null | number
  ended: boolean
  reminded: boolean
  declined: boolean
}

interface ScopeState {
  calls: Map<string, CallOccurrence>
  next: number
}

const MAX_OCCURRENCES = 256

const scopes = new Map<string, ScopeState>()

export const $callReminder = atom<CallReminder | null>(null)

export function reminderScope(owner: MeetOwner): string {
  // Only a local gateway's ephemeral loopback port changes across restarts.
  // Keep remote tunnels (even loopback URLs), profiles and non-port path components distinct.
  const gateway = owner.gateway.replace(/^(local\|https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\])):\d+(?=\/|$)/i, '$1')

  return meetOwnerKey({ ...owner, gateway })
}

function storage(): null | Storage {
  try {
    return typeof window === 'undefined' ? null : window.localStorage
  } catch {
    return null
  }
}

/** Bumped on every opt-in write. A component reading the opt-in passes the
 *  value it subscribed to as `version`, so a compiled memo recomputes on a click. */
export const $callReminderOptInVersion = atom(0)

export function callRemindersEnabled(scope: string, version = $callReminderOptInVersion.get()): boolean {
  void version

  return storage()?.getItem(REMINDER_OPT_IN_PREFIX + scope) === '1'
}

export function setCallRemindersEnabled(scope: string, enabled: boolean): void {
  const store = storage()

  if (enabled) {
    store?.setItem(REMINDER_OPT_IN_PREFIX + scope, '1')
  } else {
    store?.removeItem(REMINDER_OPT_IN_PREFIX + scope)

    if ($callReminder.get()?.scope === scope) {
      $callReminder.set(null)
    }
  }

  $callReminderOptInVersion.set($callReminderOptInVersion.get() + 1)
}

function scopeState(scope: string): ScopeState {
  let state = scopes.get(scope)

  if (!state) {
    state = { calls: new Map(), next: 0 }
    scopes.set(scope, state)
  }

  return state
}

function sharesIdentity(call: CallOccurrence, ids: string[]): boolean {
  return ids.some(id => call.ids.has(id))
}

/** Same occurrence? Dated reports must agree on the start; an undated report
 *  (a meeting app that never saw the calendar) joins an occurrence still open. */
function sameOccurrence(call: CallOccurrence, start: null | number): boolean {
  if (start === null) {
    return !call.ended
  }

  return call.start === start || (call.start === null && !call.ended)
}

/** Point a pending prompt at the occurrence that absorbed its old key. */
function retargetPending(scope: string, from: string, to: string): void {
  const pending = $callReminder.get()

  if (pending?.scope === scope && pending.call === from) {
    $callReminder.set({ ...pending, call: to })
  }
}

/** The occurrence a report belongs to, merging every occurrence it proves are one. */
function linkOccurrence(scope: string, state: ScopeState, report: CallStateReport): CallOccurrence {
  const ids = callIdentities(report)
  const start = report.scheduledStart
  const matches = [...state.calls.values()].filter(call => sharesIdentity(call, ids) && sameOccurrence(call, start))
  // Prefer the occurrence whose start the report names, else the newest open one.
  const exact = start === null ? undefined : matches.find(call => call.start === start)
  // A future calendar reservation must not steal a live meeting app's undated signal.
  const active = start === null ? [...matches].reverse().find(call => call.reminded) : undefined
  const primary = exact ?? active ?? matches.at(-1)

  if (!primary) {
    const call: CallOccurrence = {
      key: `call:${state.next++}`,
      ids: new Set(ids),
      start,
      ended: false,
      reminded: false,
      declined: false
    }

    state.calls.set(call.key, call)

    while (state.calls.size > MAX_OCCURRENCES) {
      state.calls.delete(state.calls.keys().next().value!)
    }

    return call
  }

  primary.start ??= start

  for (const other of matches) {
    // Two occurrences with different known starts stay apart even when an undated report names both.
    if (other === primary || (other.start !== null && primary.start !== null && other.start !== primary.start)) {
      continue
    }

    other.ids.forEach(id => primary.ids.add(id))
    primary.ended ||= other.ended
    primary.reminded ||= other.reminded
    primary.declined ||= other.declined
    state.calls.delete(other.key)
    retargetPending(scope, other.key, primary.key)
  }

  ids.forEach(id => primary.ids.add(id))

  return primary
}

/** Drop a pending prompt raised for an owner the window no longer shows. The
 *  occurrence stays reminded, so switching back (A→B→A) never resurrects it. */
export function retireForeignCallReminder(owner: MeetOwner): void {
  const pending = $callReminder.get()

  if (pending && pending.scope !== reminderScope(owner)) {
    $callReminder.set(null)
  }
}

/** Apply one report for the window's current owner. Returns the reminder it raised, if any. */
export function handleCallStateReport(
  report: CallStateReport,
  owner: MeetOwner,
  enabled = callRemindersEnabled(reminderScope(owner))
): CallReminder | null {
  retireForeignCallReminder(owner)

  if (!enabled || !owner.profile || report.profile !== owner.profile) {
    return null
  }

  const scope = reminderScope(owner)
  const call = linkOccurrence(scope, scopeState(scope), report)

  if (report.state === 'ended') {
    call.ended = true
    call.reminded = true

    if ($callReminder.get()?.scope === scope && $callReminder.get()?.call === call.key) {
      $callReminder.set(null)
    }

    return null
  }

  if (report.state === 'scheduled' || call.ended || call.declined || call.reminded) {
    return null
  }

  call.reminded = true
  const reminder = { scope, call: call.key, title: report.title, source: report.source }
  $callReminder.set(reminder)

  return reminder
}

export function declineCallReminder(): void {
  const pending = $callReminder.get()

  if (pending) {
    const call = scopes.get(pending.scope)?.calls.get(pending.call)

    if (call) {
      call.declined = true
    }

    $callReminder.set(null)
  }
}

export function acceptCallReminder(open: () => void): void {
  if ($callReminder.get()) {
    $callReminder.set(null)
    open()
  }
}

/** Gateway-tap handler: drops replays, other connections and malformed reports. */
export function onCallStateGatewayEvent(event: GatewayEvent): void {
  if (event.replayed || !CALL_STATE_EVENT_RE.test(String(event.type))) {
    return
  }

  // A frame tagged with a connection is accepted only from the active one; with
  // no active connection there is nothing it could belong to.
  if (event.connectionId && event.connectionId !== activeGatewayConnectionId()) {
    return
  }

  const report = parseCallStateEvent(event)
  const owner = currentMeetOwner()

  // The registry's renderer-side profile tag, when present, must agree with the payload.
  if (report && (!event.profile || event.profile === report.profile)) {
    handleCallStateReport(report, owner)
  }
}

/** What the active gateway does with this window's opt-in for the scope it names.
 *  `on` only after the gateway acknowledged the subscribe on the live socket. */
export type CallReminderDelivery = 'failed' | 'off' | 'on' | 'pending' | 'unsupported'

export const $callReminderDelivery = atom<{ scope: string; state: CallReminderDelivery }>({ scope: '', state: 'off' })

const SUBSCRIBE_METHOD = 'meeting.call_reminders.subscribe'

interface HeldSubscription {
  gateway: HermesGateway
  profile: string
  link: number
}

// Bumped when a socket stops being open: the gateway forgets its subscriptions
// on disconnect, so a hold from an older link is already gone server-side.
const socketLinks = new WeakMap<HermesGateway, number>()
const linkOf = (gateway: HermesGateway): number => socketLinks.get(gateway) ?? 0

let held: HeldSubscription | null = null
let queue: Promise<void> = Promise.resolve()

/** The subscription this window should hold right now, else null (default). */
function wantedSubscription(): (HeldSubscription & { scope: string }) | null {
  const gateway = $gateway.get()
  const owner = currentMeetOwner()
  const scope = reminderScope(owner)

  if (!installs || !gateway || !owner.profile || $gatewayState.get() !== 'open' || !callRemindersEnabled(scope)) {
    return null
  }

  return { gateway, profile: owner.profile, link: linkOf(gateway), scope }
}

function sameHold(a: HeldSubscription, b: HeldSubscription): boolean {
  return a.gateway === b.gateway && a.profile === b.profile && a.link === b.link
}

function deliveryFailure(error: unknown): CallReminderDelivery {
  return error instanceof JsonRpcGatewayError && error.code === -32601 ? 'unsupported' : 'failed'
}

/** One reconcile step. Steps run strictly in order and each reads the CURRENT
 *  wanted state, so a reply landing after the owner moved on is undone by the
 *  step queued behind it rather than trusted. */
async function reconcileSubscription(): Promise<void> {
  const want = wantedSubscription()
  const scope = want?.scope ?? reminderScope(currentMeetOwner())

  if (held && !(want && sameHold(held, want))) {
    const old = held
    held = null

    // A hold from a dropped link is already gone; otherwise opt out on THAT socket.
    if (old.link === linkOf(old.gateway)) {
      await old.gateway.request(SUBSCRIBE_METHOD, { profile: old.profile, enabled: false }).catch(() => undefined)
    }
  }

  if (!want) {
    $callReminderDelivery.set({ scope, state: 'off' })

    return
  }

  const current = wantedSubscription()
  if (held || !current || current.scope !== scope || !sameHold(current, want)) {
    return
  }

  $callReminderDelivery.set({ scope, state: 'pending' })

  try {
    await want.gateway.request(SUBSCRIBE_METHOD, { profile: want.profile, enabled: true })
    held = { gateway: want.gateway, profile: want.profile, link: want.link }
    const now = wantedSubscription()
    $callReminderDelivery.set({ scope, state: now && sameHold(held, now) ? 'on' : 'pending' })
  } catch (error) {
    // A reply for a socket that has since dropped says nothing about the next one.
    if (want.link === linkOf(want.gateway)) {
      $callReminderDelivery.set({ scope, state: deliveryFailure(error) })
    }
  }
}

/** Queue a reconcile; resolves once it (and everything before it) ran. */
export function syncCallReminderSubscription(): Promise<void> {
  queue = queue.then(reconcileSubscription, reconcileSubscription)

  return queue
}

function noteGatewayState(state: string): void {
  const gateway = $gateway.get()

  if (gateway && state !== 'open') {
    socketLinks.set(gateway, linkOf(gateway) + 1)
  }

  void syncCallReminderSubscription()
}

let installs = 0
let dispose: (() => void) | null = null

/** Refcounted subscription, held by mounted Meeting notes hosts. */
export function installCallReminders(): () => void {
  installs += 1

  if (!dispose) {
    const sync = () => void syncCallReminderSubscription()

    const retire = () => {
      retireForeignCallReminder(currentMeetOwner())
      sync()
    }

    const onPreferenceChange = (event: StorageEvent) => {
      const scope = reminderScope(currentMeetOwner())
      if (event.key !== null && event.key !== REMINDER_OPT_IN_PREFIX + scope) {
        return
      }
      if (!callRemindersEnabled(scope) && $callReminder.get()?.scope === scope) {
        $callReminder.set(null)
      }
      $callReminderOptInVersion.set($callReminderOptInVersion.get() + 1)
    }
    window.addEventListener('storage', onPreferenceChange)
    const offs = [
      () => window.removeEventListener('storage', onPreferenceChange),
      onGatewayEvent('*', onCallStateGatewayEvent),
      $activeGatewayProfile.listen(retire),
      $connection.listen(retire),
      $gateway.listen(sync),
      $gatewayState.listen(noteGatewayState),
      $callReminderOptInVersion.listen(sync)
    ]

    dispose = () => offs.forEach(off => off())
    sync()
  }

  return () => {
    installs -= 1

    if (installs === 0) {
      dispose?.()
      dispose = null
      // Nobody listens any more: release the gateway-side opt-in too.
      void syncCallReminderSubscription()
    }
  }
}

/** Test-only: forget every scope's links, prompts and declines. */
export function resetCallRemindersForTests(): void {
  scopes.clear()
  $callReminder.set(null)
  held = null
  queue = Promise.resolve()
  $callReminderDelivery.set({ scope: '', state: 'off' })
}
