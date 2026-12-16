// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $activeGatewayProfile } from '@/store/profile'

import {
  $callReminder,
  acceptCallReminder,
  callRemindersEnabled,
  declineCallReminder,
  handleCallStateReport,
  installCallReminders,
  onCallStateGatewayEvent,
  parseCallStateEvent,
  reminderScope,
  resetCallRemindersForTests,
  setCallRemindersEnabled
} from './call-reminders'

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
})
