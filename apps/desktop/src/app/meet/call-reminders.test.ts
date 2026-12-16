// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import {
  $callReminder,
  acceptCallReminder,
  callRemindersEnabled,
  declineCallReminder,
  handleCallStateReport,
  parseCallStateEvent,
  reminderScope,
  resetCallRemindersForTests,
  setCallRemindersEnabled
} from './call-reminders'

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
    expect(handleCallStateReport(frame('meet', { call_id: 'm9', join_url: `${url}/?pli=1`, state: 'started' }), owner)).toBeNull()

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
})
