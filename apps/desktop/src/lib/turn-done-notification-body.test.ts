import { describe, expect, it } from 'vitest'

import { TURN_DONE_BODY_FALLBACK, TURN_DONE_BODY_MAX, turnDoneNotificationBody } from './turn-done-notification-body'

describe('turnDoneNotificationBody', () => {
  it('uses the assistant reply when present', () => {
    expect(turnDoneNotificationBody('The build is green.')).toBe('The build is green.')
  })

  it('truncates long replies to 140 characters', () => {
    const reply = 'a'.repeat(200)
    expect(turnDoneNotificationBody(reply)).toBe('a'.repeat(TURN_DONE_BODY_MAX))
    expect(turnDoneNotificationBody(reply).length).toBe(TURN_DONE_BODY_MAX)
  })

  it('falls back to a generic phrase when content is missing, not the session title (#88488)', () => {
    expect(turnDoneNotificationBody(undefined)).toBe(TURN_DONE_BODY_FALLBACK)
    expect(turnDoneNotificationBody('')).toBe(TURN_DONE_BODY_FALLBACK)
    expect(turnDoneNotificationBody('   ')).toBe(TURN_DONE_BODY_FALLBACK)
  })

  // The localized fallback is the only channel the i18n copy reaches the result
  // through; every earlier fallback assertion passed TURN_DONE_BODY_FALLBACK itself,
  // so deleting the whole fallback parameter kept the suite green (review follow-up).
  // These pin the real per-locale values from the i18n files so a broken fallback
  // path or an emptied locale string flips a test.
  it('uses the caller-supplied localized fallback, not the hardcoded English one', () => {
    expect(turnDoneNotificationBody('', '消息已完成。')).toBe('消息已完成。')
    expect(turnDoneNotificationBody(null, '訊息已完成。')).toBe('訊息已完成。')
    expect(turnDoneNotificationBody('   ', 'メッセージが完了しました。')).toBe('メッセージが完了しました。')
    expect(turnDoneNotificationBody(undefined, 'اكتملت الرسالة.')).toBe('اكتملت الرسالة.')
  })

  it('truncates a localized fallback to the same 140-character cap', () => {
    expect(turnDoneNotificationBody(undefined, '完'.repeat(200)).length).toBe(TURN_DONE_BODY_MAX)
  })

  it('ignores a blank i18n fallback and still avoids an empty body', () => {
    expect(turnDoneNotificationBody('', '')).toBe(TURN_DONE_BODY_FALLBACK)
    expect(turnDoneNotificationBody(null, '   ')).toBe(TURN_DONE_BODY_FALLBACK)
  })
})
