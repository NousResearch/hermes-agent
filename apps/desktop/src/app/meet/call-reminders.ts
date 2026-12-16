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
 * - One call, one prompt: reports are linked by any shared identity (iCal UID,
 *   join URL, or the plugin's own call id), so a calendar entry and the
 *   meeting app reporting the same call, one of them late, prompt once.
 * - A declined call never prompts again in this window.
 * - Events for another profile or another connection are ignored.
 */

import type { GatewayEvent } from '@hermes/shared'
import { atom } from 'nanostores'

import { onGatewayEvent } from '@/contrib/events'
import { activeGatewayConnectionId } from '@/store/gateway'
import { currentMeetOwner, type MeetOwner, meetOwnerKey } from '@/store/meet'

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
 *  `source` must be the plugin named in the event type (no spelling a neighbour). */
export function parseCallStateEvent(event: Pick<GatewayEvent, 'payload' | 'type'>): CallStateReport | null {
  const match = CALL_STATE_EVENT_RE.exec(String(event.type))
  const p = event.payload as Record<string, unknown> | undefined

  if (!match || !p || typeof p !== 'object' || p.schema !== 1 || p.source !== match[1]) {
    return null
  }

  const callId = str(p.call_id)
  const profile = str(p.profile)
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

function normalizeJoinUrl(raw: string): string {
  try {
    const url = new URL(raw)

    return `${url.host.toLowerCase()}${url.pathname.replace(/\/+$/, '')}`
  } catch {
    return raw.toLowerCase()
  }
}

/** Every identity a report can be matched on, strongest first. */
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

interface ScopeState {
  links: Map<string, string>
  reminded: Set<string>
  declined: Set<string>
}

const scopes = new Map<string, ScopeState>()

export const $callReminder = atom<CallReminder | null>(null)

export function reminderScope(owner: MeetOwner): string {
  return meetOwnerKey(owner)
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
    state = { links: new Map(), reminded: new Set(), declined: new Set() }
    scopes.set(scope, state)
  }

  return state
}

/** The canonical call key for a report, linking all its identities to it. */
function linkCall(state: ScopeState, report: CallStateReport): string {
  const ids = callIdentities(report)
  const known = ids.map(id => state.links.get(id)).find(Boolean)
  const canonical = known ?? ids[0]

  for (const id of ids) {
    const previous = state.links.get(id)

    // A second identity seen for a call already known by another key: merge.
    if (previous && previous !== canonical) {
      for (const [key, value] of state.links) {
        if (value === previous) {
          state.links.set(key, canonical)
        }
      }

      for (const set of [state.reminded, state.declined]) {
        if (set.delete(previous)) {
          set.add(canonical)
        }
      }
    }

    state.links.set(id, canonical)
  }

  return canonical
}

/** Apply one report for the window's current owner. Returns the reminder it raised, if any. */
export function handleCallStateReport(
  report: CallStateReport,
  owner: MeetOwner,
  enabled = callRemindersEnabled(reminderScope(owner))
): CallReminder | null {
  if (!enabled || report.profile !== owner.profile) {
    return null
  }

  const scope = reminderScope(owner)
  const state = scopeState(scope)
  const call = linkCall(state, report)
  const pending = $callReminder.get()

  if (report.state === 'ended') {
    if (pending?.scope === scope && pending.call === call) {
      $callReminder.set(null)
    }

    state.reminded.add(call)

    return null
  }

  if (report.state === 'scheduled') {
    return null
  }

  if (state.declined.has(call) || state.reminded.has(call)) {
    // Keep a pending prompt pointed at the merged call key.
    if (pending?.scope === scope && pending.call !== call && state.links.get(pending.call) === call) {
      $callReminder.set({ ...pending, call })
    }

    return null
  }

  state.reminded.add(call)
  const reminder = { scope, call, title: report.title, source: report.source }
  $callReminder.set(reminder)

  return reminder
}

export function declineCallReminder(): void {
  const pending = $callReminder.get()

  if (pending) {
    scopeState(pending.scope).declined.add(pending.call)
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

  const active = activeGatewayConnectionId()

  if (event.connectionId && active && event.connectionId !== active) {
    return
  }

  const report = parseCallStateEvent(event)

  if (report) {
    handleCallStateReport(report, currentMeetOwner())
  }
}

let installs = 0
let dispose: (() => void) | null = null

/** Refcounted subscription, held by mounted Meeting notes hosts. */
export function installCallReminders(): () => void {
  installs += 1
  dispose ??= onGatewayEvent('*', onCallStateGatewayEvent)

  return () => {
    installs -= 1

    if (installs === 0) {
      dispose?.()
      dispose = null
    }
  }
}

/** Test-only: forget every scope's links, prompts and declines. */
export function resetCallRemindersForTests(): void {
  scopes.clear()
  $callReminder.set(null)
}
