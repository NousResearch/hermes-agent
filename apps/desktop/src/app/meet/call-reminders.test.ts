// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { $gateway } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'

import {
  $callReminder,
  $callReminderDelivery,
  acceptCallReminder,
  callRemindersEnabled,
  declineCallReminder,
  handleCallStateReport,
  installCallReminders,
  onCallStateGatewayEvent,
  parseCallStateEvent,
  REMINDER_OPT_IN_PREFIX,
  reminderScope,
  resetCallRemindersForTests,
  setCallRemindersEnabled,
  syncCallReminderSubscription
} from './call-reminders'
import pythonFrames from './python-call-state-frames.json'

const gateway = vi.hoisted(() => ({ active: null as null | string }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  activeGatewayConnectionId: () => gateway.active
}))

const owner = { profile: 'work', gateway: 'local|' }
const other = { profile: 'home', gateway: 'local|' }

// The frame `speech.meetings.call_state.publish_call_state` emits (see tests/speech/test_meeting_call_state.py).
function frame(source: string, payload: Record<string, unknown>) {
  return parseCallStateEvent({
    type: `plugin.${source}.meeting.call_state`,
    payload: { schema: 1, source, title: 'Standup', profile: 'work', ...payload }
  } as never)!
}

beforeEach(() => {
  localStorage.clear()
  resetCallRemindersForTests()
  gateway.active = null
})

afterEach(() => resetCallRemindersForTests())

describe('call reminders', () => {
  it('is off by default and stays silent until opted in for this gateway + profile', () => {
    const started = frame('cal', { call_id: 'e1', state: 'started' })

    expect(callRemindersEnabled(reminderScope(owner))).toBe(false)
    expect(handleCallStateReport(started, owner)).toBeNull()

    setCallRemindersEnabled(reminderScope(other), true)
    expect(handleCallStateReport(started, owner)).toBeNull()

    setCallRemindersEnabled(reminderScope(owner), true)
    expect(handleCallStateReport(started, other)).toBeNull() // payload profile is "work"
    expect(handleCallStateReport(started, owner)?.title).toBe('Standup')
  })

  it('prompts once for a scheduled call that starts late across sources, never after a decline', () => {
    setCallRemindersEnabled(reminderScope(owner), true)
    const url = 'https://meet.example.com/abc-defg'

    handleCallStateReport(frame('cal', { call_id: 'e1', ical_uid: 'U1', join_url: url, state: 'scheduled' }), owner)
    expect(handleCallStateReport(frame('cal', { call_id: 'e1', state: 'starting' }), owner)).not.toBeNull()
    // The meeting app sees the same call go live 7 minutes late, by join URL only.
    expect(
      handleCallStateReport(frame('meet', { call_id: 'm9', join_url: `${url}/?pli=1`, state: 'started' }), owner)
    ).toBeNull()

    declineCallReminder()
    expect($callReminder.get()).toBeNull()
    expect(handleCallStateReport(frame('meet', { call_id: 'm9', state: 'started' }), owner)).toBeNull()

    // A different call still prompts; accepting only opens notes.
    let opened = 0
    expect(handleCallStateReport(frame('cal', { call_id: 'e2', state: 'started' }), owner)).not.toBeNull()
    acceptCallReminder(() => (opened += 1))
    expect(opened).toBe(1)
    expect($callReminder.get()).toBeNull()
  })

  it('refuses a payload whose source spells another plugin, or an unknown state', () => {
    expect(
      parseCallStateEvent({
        type: 'plugin.cal.meeting.call_state',
        payload: { schema: 1, source: 'other', call_id: 'x', state: 'started', profile: 'work' }
      } as never)
    ).toBeNull()
    expect(
      parseCallStateEvent({
        type: 'plugin.cal.meeting.call_state',
        payload: { schema: 1, source: 'cal', call_id: 'x', state: 'recording', profile: 'work' }
      } as never)
    ).toBeNull()
  })

  it('drops a connection-tagged frame when no connection is active; untagged and active-tagged frames still land', () => {
    $activeGatewayProfile.set('work')
    const self = { profile: 'work', gateway: '' }
    setCallRemindersEnabled(reminderScope(self), true)
    const event = (call_id: string, extra: Record<string, unknown> = {}) =>
      ({
        type: 'plugin.cal.meeting.call_state',
        payload: { schema: 1, source: 'cal', call_id, state: 'started', profile: 'work' },
        ...extra
      }) as never

    onCallStateGatewayEvent(event('foreign', { connectionId: 'remote-1' }))
    expect($callReminder.get()).toBeNull()
    onCallStateGatewayEvent(event('tag-disagrees', { profile: 'home' }))
    expect($callReminder.get()).toBeNull()

    onCallStateGatewayEvent(event('untagged'))
    expect($callReminder.get()?.source).toBe('cal')
    resetCallRemindersForTests()
    gateway.active = 'remote-1'
    onCallStateGatewayEvent(event('active-tagged', { connectionId: 'remote-1' }))
    expect($callReminder.get()).not.toBeNull()
  })

  it('requires the payload to state its profile exactly', () => {
    for (const profile of ['', ' work', 'work ', undefined]) {
      expect(
        parseCallStateEvent({
          type: 'plugin.cal.meeting.call_state',
          payload: { schema: 1, source: 'cal', call_id: 'x', state: 'started', profile }
        } as never)
      ).toBeNull()
    }

    expect(
      handleCallStateReport(
        { ...frame('cal', { call_id: 'x', state: 'started' }), profile: '' },
        { profile: '', gateway: '' },
        true
      )
    ).toBeNull()
  })

  it('prompts once per occurrence of a recurring call, keeping late reports on their occurrence', () => {
    setCallRemindersEnabled(reminderScope(owner), true)
    const week = 7 * 24 * 3600
    const s1 = 1_765_900_800
    const ids = { ical_uid: 'weekly@example.com', join_url: 'urltok:standup' }

    expect(
      handleCallStateReport(frame('cal', { call_id: 'e1', ...ids, scheduled_start: s1, state: 'starting' }), owner)
    ).not.toBeNull()
    declineCallReminder()
    handleCallStateReport(
      frame('cal', { call_id: 'e1', ...ids, scheduled_start: s1 + week, state: 'scheduled' }),
      owner
    )
    // The meeting app reports it live late, undated and by join URL: same occurrence.
    expect(
      handleCallStateReport(frame('meet', { call_id: 'm9', join_url: ids.join_url, state: 'started' }), owner)
    ).toBeNull()
    handleCallStateReport(frame('cal', { call_id: 'e1', ...ids, scheduled_start: s1, state: 'ended' }), owner)
    // A delayed report for that finished occurrence stays quiet.
    expect(
      handleCallStateReport(frame('cal', { call_id: 'e1', ...ids, scheduled_start: s1, state: 'started' }), owner)
    ).toBeNull()

    // Next week: same UID, URL and id, new start -> a new prompt.
    expect(
      handleCallStateReport(
        frame('cal', { call_id: 'e1', ...ids, scheduled_start: s1 + week, state: 'starting' }),
        owner
      )
    ).not.toBeNull()
  })

  it('retires a prompt when an ending report names a merged alias of its call', () => {
    setCallRemindersEnabled(reminderScope(owner), true)

    expect(
      handleCallStateReport(frame('meet', { call_id: 'm9', join_url: 'urltok:x', state: 'started' }), owner)
    ).not.toBeNull()
    handleCallStateReport(frame('cal', { call_id: 'e1', ical_uid: 'U1', state: 'scheduled' }), owner)
    // The calendar's end report is the first to link its UID to the meeting app's URL.
    handleCallStateReport(frame('cal', { call_id: 'e1', ical_uid: 'U1', join_url: 'urltok:x', state: 'ended' }), owner)
    expect($callReminder.get()).toBeNull()
  })

  it('retires a prompt when the window switches owner, and does not resurrect it on A -> B -> A', () => {
    $activeGatewayProfile.set('work')
    const self = { profile: 'work', gateway: '' }
    setCallRemindersEnabled(reminderScope(self), true)
    const off = installCallReminders()

    try {
      expect(handleCallStateReport(frame('cal', { call_id: 'e1', state: 'started' }), self)).not.toBeNull()
      $activeGatewayProfile.set('home')
      expect($callReminder.get()).toBeNull()
      $activeGatewayProfile.set('work')
      expect($callReminder.get()).toBeNull()
      expect(handleCallStateReport(frame('cal', { call_id: 'e1', state: 'started' }), self)).toBeNull()
      // Control: a different call on the returned owner still prompts.
      expect(handleCallStateReport(frame('cal', { call_id: 'e2', state: 'started' }), self)).not.toBeNull()
    } finally {
      off()
    }
  })

  it('replays real Python adapter frames: one untitled prompt per occurrence across sources', () => {
    // Written by tests/speech/test_meeting_call_state.py from speech.meetings.call_state itself.
    const frames = pythonFrames

    $activeGatewayProfile.set('work')
    const workOwner = { profile: 'work', gateway: '' }
    const replay = (index: number) => onCallStateGatewayEvent(frames[index] as never)

    replay(1)
    expect($callReminder.get()).toBeNull() // off by default

    setCallRemindersEnabled(reminderScope(workOwner), true)
    replay(0) // scheduled
    expect($callReminder.get()).toBeNull()
    replay(1) // starting
    const first = $callReminder.get()
    expect(first).toMatchObject({ source: 'calendar', title: null }) // the prompt falls back to "A call is starting"
    replay(2) // the meeting app, matched only by the opaque join-link token
    expect($callReminder.get()).toBe(first)
    replay(3) // ended
    expect($callReminder.get()).toBeNull()
    replay(4) // next week's occurrence of the same call
    expect($callReminder.get()).toMatchObject({ source: 'calendar', title: null })
    expect($callReminder.get()?.call).not.toBe(first?.call)
  })
})

describe('call reminder gateway subscription', () => {
  const METHOD = 'meeting.call_reminders.subscribe'
  const workOwner = { profile: 'work', gateway: '' }

  function fakeGateway(reply: (params: Record<string, unknown>) => Promise<unknown> = async () => ({})) {
    const request = vi.fn((_method: string, params: Record<string, unknown>) => reply(params))

    return { gateway: { request } as unknown as HermesGateway, request }
  }

  const calls = (request: ReturnType<typeof fakeGateway>['request']) =>
    request.mock.calls.map(([method, params]) => [method, params.profile, params.enabled])

  beforeEach(() => {
    $activeGatewayProfile.set('work')
    $gatewayState.set('open')
  })

  afterEach(() => {
    $gateway.set(null)
    $gatewayState.set('idle')
  })

  it('keeps local preferences across port changes but separates remote routes', () => {
    const scope = (mode: string, port: number) =>
      reminderScope({ ...workOwner, gateway: `${mode}|http://127.0.0.1:${port}` })
    expect(scope('local', 40111)).toBe(scope('local', 40112))
    expect(scope('remote', 40111)).not.toBe(scope('remote', 40112))
  })

  it('retires a prompt and unsubscribes when another window disables reminders', async () => {
    const a = fakeGateway()
    $gateway.set(a.gateway)
    const off = installCallReminders()
    try {
      const scope = reminderScope(workOwner)
      setCallRemindersEnabled(scope, true)
      await syncCallReminderSubscription()
      handleCallStateReport(frame('cal', { call_id: 'now', state: 'started' }), workOwner)
      expect($callReminder.get()).not.toBeNull()
      const key = REMINDER_OPT_IN_PREFIX + scope
      window.localStorage.removeItem(key)
      window.dispatchEvent(new StorageEvent('storage', { key }))
      expect($callReminder.get()).toBeNull()
      await vi.waitFor(() => expect(calls(a.request).at(-1)).toEqual([METHOD, 'work', false]))
    } finally {
      off()
    }
  })

  it('subscribes only after opt-in, drops it on opt-out and owner switch, resubscribes after reconnect', async () => {
    const a = fakeGateway()
    const b = fakeGateway()
    $gateway.set(a.gateway)
    const off = installCallReminders()

    try {
      await syncCallReminderSubscription()
      expect(a.request).not.toHaveBeenCalled() // default off

      setCallRemindersEnabled(reminderScope(workOwner), true)
      await syncCallReminderSubscription()
      expect(calls(a.request)).toEqual([[METHOD, 'work', true]])
      expect($callReminderDelivery.get()).toEqual({ scope: reminderScope(workOwner), state: 'on' })

      $activeGatewayProfile.set('home') // not opted in there
      await syncCallReminderSubscription()
      $activeGatewayProfile.set('work')
      await syncCallReminderSubscription()
      expect(calls(a.request).slice(1)).toEqual([
        [METHOD, 'work', false],
        [METHOD, 'work', true]
      ])

      // The gateway forgets a subscription on disconnect: nothing to undo, re-send on reopen.
      $gatewayState.set('closed')
      await syncCallReminderSubscription()
      $gatewayState.set('open')
      await syncCallReminderSubscription()
      expect(calls(a.request).slice(3)).toEqual([[METHOD, 'work', true]])

      // Another socket becomes active: opt out on the old one, in on the new one.
      $gateway.set(b.gateway)
      await syncCallReminderSubscription()
      expect(calls(a.request).slice(4)).toEqual([[METHOD, 'work', false]])
      expect(calls(b.request)).toEqual([[METHOD, 'work', true]])

      setCallRemindersEnabled(reminderScope(workOwner), false)
      await syncCallReminderSubscription()
      expect(calls(b.request).slice(1)).toEqual([[METHOD, 'work', false]])
      expect($callReminderDelivery.get().state).toBe('off')
    } finally {
      off()
    }

    await syncCallReminderSubscription()
    expect(a.request).toHaveBeenCalledTimes(5)
    expect(b.request).toHaveBeenCalledTimes(2)
  })

  it('undoes a subscribe acknowledged after the owner already moved on', async () => {
    let ack!: () => void
    const pending = fakeGateway(params =>
      params.enabled ? new Promise(resolve => (ack = () => resolve({}))) : Promise.resolve({})
    )
    $gateway.set(pending.gateway)
    setCallRemindersEnabled(reminderScope(workOwner), true)
    const off = installCallReminders()

    try {
      await vi.waitFor(() => expect(pending.request).toHaveBeenCalled())
      $activeGatewayProfile.set('home') // switched while the subscribe is in flight
      ack()
      await syncCallReminderSubscription()
      expect(calls(pending.request)).toEqual([
        [METHOD, 'work', true],
        [METHOD, 'work', false]
      ])
      expect($callReminderDelivery.get()).toEqual({
        scope: reminderScope({ ...workOwner, profile: 'home' }),
        state: 'off'
      })
    } finally {
      off()
    }
  })

  it('reports a gateway without the method as unsupported, never as on', async () => {
    const old = fakeGateway(() => Promise.reject(new JsonRpcGatewayError('unknown method', { code: -32601 })))
    $gateway.set(old.gateway)
    setCallRemindersEnabled(reminderScope(workOwner), true)
    const off = installCallReminders()

    try {
      await syncCallReminderSubscription()
      expect($callReminderDelivery.get()).toEqual({ scope: reminderScope(workOwner), state: 'unsupported' })
    } finally {
      off()
    }
  })
})
