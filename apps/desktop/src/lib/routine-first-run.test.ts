import { describe, expect, it } from 'vitest'

import {
  agentClockZone,
  type FirstRunPick,
  firstRunText,
  isKnownZone,
  nextFirstRun,
  zoneClockText
} from './routine-first-run'

// Thursday 19 November 2026, in the test's local zone.
const at = (day: number, hour: number, minute = 0) => new Date(2026, 10, day, hour, minute).getTime()
const NOW = at(19, 10, 30)

const pick = (patch: Partial<FirstRunPick>): FirstRunPick => ({
  date: '2026-11-25',
  frequency: 'daily',
  monthday: '1',
  time: '09:00',
  weekday: '1',
  ...patch
})

describe('the first run of a routine still being set up', () => {
  it('says nothing before a frequency is picked, or for words the page cannot read', () => {
    expect(nextFirstRun(null, NOW)).toBeNull()
    expect(nextFirstRun(pick({ frequency: 'custom' }), NOW)).toBeNull()
    expect(nextFirstRun(pick({ time: '' }), NOW)).toBeNull()
  })

  it('runs a daily routine today while its time is still ahead, else tomorrow', () => {
    expect(nextFirstRun(pick({ time: '14:00' }), NOW)).toEqual({ at: new Date(at(19, 14)), style: 'relative' })
    expect(nextFirstRun(pick({ time: '09:00' }), NOW)).toEqual({ at: new Date(at(20, 9)), style: 'relative' })
    expect(firstRunText(nextFirstRun(pick({ time: '09:00' }), NOW)!, 'en-US', NOW)).toBe('tomorrow, 9:00 AM')
    expect(firstRunText(nextFirstRun(pick({ time: '14:00' }), NOW)!, 'en-US', NOW)).toBe('today, 2:00 PM')
  })

  it('runs an hourly routine at the next top of the hour', () => {
    expect(nextFirstRun(pick({ frequency: 'hourly' }), NOW)).toEqual({ at: new Date(at(19, 11)), style: 'relative' })
  })

  it('skips the weekend for a weekday routine, and dates a start past tomorrow', () => {
    const friday = at(20, 18)
    const next = nextFirstRun(pick({ frequency: 'weekdays' }), friday)!

    expect(next.at).toEqual(new Date(at(23, 9)))
    expect(next.style).toBe('date')
    expect(firstRunText(next, 'en-US', friday)).toBe('Mon, Nov 23, 9:00 AM')
    expect(nextFirstRun(pick({ frequency: 'weekdays' }), NOW)?.style).toBe('relative')
  })

  it('always dates a weekly or monthly routine', () => {
    const weekly = nextFirstRun(pick({ frequency: 'weekly', weekday: '5' }), NOW)!

    expect(weekly).toEqual({ at: new Date(at(20, 9)), style: 'date' })
    expect(firstRunText(weekly, 'en-US', NOW)).toBe('Fri, Nov 20, 9:00 AM')
    expect(nextFirstRun(pick({ frequency: 'weekly', weekday: '4', time: '08:00' }), NOW)?.at).toEqual(
      new Date(at(26, 8))
    )
    expect(nextFirstRun(pick({ frequency: 'monthly', monthday: '19', time: '11:00' }), NOW)).toEqual({
      at: new Date(at(19, 11)),
      style: 'date'
    })
    expect(nextFirstRun(pick({ frequency: 'monthly', monthday: '1' }), NOW)?.at).toEqual(new Date(2026, 11, 1, 9, 0))
  })

  it('skips months without the day, as the scheduler does', () => {
    const january = new Date(2027, 0, 31, 12).getTime()

    expect(nextFirstRun(pick({ frequency: 'monthly', monthday: '31' }), january)?.at).toEqual(
      new Date(2027, 2, 31, 9, 0)
    )
  })

  it('names the one run of a one-off routine, with the year once it is not this year', () => {
    const once = nextFirstRun(pick({ date: '2026-11-25', frequency: 'once', time: '16:15' }), NOW)!

    expect(once).toEqual({ at: new Date(at(25, 16, 15)), style: 'once' })
    expect(firstRunText(once, 'en-US', NOW)).toBe('Wed, Nov 25, 4:15 PM')
    expect(firstRunText(nextFirstRun(pick({ date: '2027-01-04', frequency: 'once' }), NOW)!, 'en-US', NOW)).toBe(
      'Mon, Jan 4, 2027, 9:00 AM'
    )
    expect(nextFirstRun(pick({ date: '', frequency: 'once' }), NOW)).toBeNull()
  })
})

describe('a routine pinned to a named zone', () => {
  const utc = (iso: string) => Date.parse(iso)

  it('runs 09:00 New York on New York time across the weeks the two DST changes differ', () => {
    // 27 Oct 2026: Paris already left summer time, New York has not (5 h apart).
    const lateOctober = nextFirstRun(pick({ time: '09:00' }), utc('2026-10-27T08:00:00Z'), 'America/New_York')!
    // 3 Nov 2026: both on standard time again (6 h apart).
    const november = nextFirstRun(pick({ time: '09:00' }), utc('2026-11-03T08:00:00Z'), 'America/New_York')!

    expect(lateOctober.at.toISOString()).toBe('2026-10-27T13:00:00.000Z')
    expect(november.at.toISOString()).toBe('2026-11-03T14:00:00.000Z')
    expect(zoneClockText(lateOctober.at, 'America/New_York', 'en-US')).toBe('9:00 AM')
    expect(zoneClockText(lateOctober.at, 'Europe/Paris', 'en-GB')).toBe('14:00')
    expect(zoneClockText(november.at, 'Europe/Paris', 'en-GB')).toBe('15:00')
  })

  it("reads weekdays and month days on the zone's calendar, not the viewer's", () => {
    // Friday 23:30 in New York is already Saturday in Paris; the next weekday run is Monday in New York.
    const friday = utc('2026-11-07T04:30:00Z')
    const next = nextFirstRun(pick({ frequency: 'weekdays', time: '09:00' }), friday, 'America/New_York')!

    expect(next.at.toISOString()).toBe('2026-11-09T14:00:00.000Z')
  })

  it('tops the hour on a half-hour zone at its own hour', () => {
    const next = nextFirstRun(pick({ frequency: 'hourly' }), utc('2026-11-19T10:10:00Z'), 'Asia/Kolkata')!

    expect(next.at.toISOString()).toBe('2026-11-19T10:30:00.000Z')
  })
})

describe("a pinned zone around its clock changes, on the scheduler's rules", () => {
  it('runs inside the repeated fall-back hour at its first occurrence still ahead', () => {
    // 1 Nov 2026 06:15Z is 01:15 EST, the second 01:xx in New York; 01:30 EST (06:30Z) is still ahead.
    const run = nextFirstRun(pick({ time: '01:30' }), Date.parse('2026-11-01T06:15:00Z'), 'America/New_York')

    expect(run?.at.toISOString()).toBe('2026-11-01T06:30:00.000Z')
  })

  it('takes the earlier occurrence of a repeated hour while both are ahead', () => {
    const run = nextFirstRun(pick({ time: '01:30' }), Date.parse('2026-11-01T04:00:00Z'), 'America/New_York')

    expect(run?.at.toISOString()).toBe('2026-11-01T05:30:00.000Z')
  })

  it('never reruns a wall time already passed in the first half of a repeated hour', () => {
    // 1 Nov 2026 05:30Z is 01:30 EDT: the scheduler's next wall hour is 02:00 (EST, 07:00Z), not 01:00 EST.
    const hourly = nextFirstRun(pick({ frequency: 'hourly' }), Date.parse('2026-11-01T05:30:00Z'), 'America/New_York')
    // 7 Nov 2027 05:45Z is 01:45 EDT: 01:30 has passed on the wall, so the next run is 8 Nov 01:30 EST.
    const daily = nextFirstRun(pick({ time: '01:30' }), Date.parse('2027-11-07T05:45:00Z'), 'America/New_York')

    expect(hourly?.at.toISOString()).toBe('2026-11-01T07:00:00.000Z')
    expect(daily?.at.toISOString()).toBe('2027-11-08T06:30:00.000Z')
  })

  it('reads a skipped spring-forward time on the offset before the change', () => {
    // 14 Mar 2027: 02:30 does not exist in New York; the scheduler's fold-0 reading is 02:30 EST = 07:30Z.
    const run = nextFirstRun(pick({ time: '02:30' }), Date.parse('2027-03-14T05:00:00Z'), 'America/New_York')

    expect(run?.at.toISOString()).toBe('2027-03-14T07:30:00.000Z')
  })

  it('previews nothing for a zone this runtime does not know, and formats it without throwing', () => {
    expect(isKnownZone('Mars/Olympus_Mons')).toBe(false)
    expect(nextFirstRun(pick({}), NOW, 'Mars/Olympus_Mons')).toBeNull()
    expect(() => zoneClockText(new Date(NOW), 'Mars/Olympus_Mons', 'en-US')).not.toThrow()
  })
})

describe("a routine that follows its agent's zone", () => {
  it("reads its time on the agent computer's clock, named or only an offset, not on this device's", () => {
    const now = Date.parse('2026-11-19T10:10:00Z')
    const named = nextFirstRun(
      pick({ time: '09:00' }),
      now,
      agentClockZone({ timezone: 'Asia/Tokyo', utc_offset_minutes: 540 })
    )!
    const offsetOnly = nextFirstRun(
      pick({ time: '09:00' }),
      now,
      agentClockZone({ timezone: '', utc_offset_minutes: 540 })
    )!

    expect(named.at.toISOString()).toBe('2026-11-20T00:00:00.000Z')
    expect(offsetOnly.at.toISOString()).toBe('2026-11-20T00:00:00.000Z')
    // An older gateway (no clock route): nothing better than this device's clock.
    expect(agentClockZone(null)).toBe('')
  })

  it('keeps an unnamed half- or quarter-hour offset, either side of UTC, for the preview', () => {
    const now = Date.parse('2026-11-19T10:10:00Z')
    const at = (minutes: number) =>
      nextFirstRun(
        pick({ time: '09:00' }),
        now,
        agentClockZone({ timezone: '', utc_offset_minutes: minutes })
      )!.at.toISOString()

    expect(at(345)).toBe('2026-11-20T03:15:00.000Z') // UTC+5:45
    expect(at(330)).toBe('2026-11-20T03:30:00.000Z') // UTC+5:30
    expect(at(-210)).toBe('2026-11-19T12:30:00.000Z') // UTC-3:30, 09:00 still ahead today
    expect(at(-570)).toBe('2026-11-19T18:30:00.000Z') // UTC-9:30
    expect(agentClockZone({ timezone: '', utc_offset_minutes: -210 })).toBe('UTC-03:30')
    expect(zoneClockText(new Date('2026-11-20T03:15:00Z'), 'UTC+05:45', 'en-US')).toBe('9:00 AM')
    // A real name wins over its offset, so the agent's clock changes still count.
    const summer = nextFirstRun(
      pick({ time: '09:00' }),
      Date.parse('2026-07-01T00:00:00Z'),
      agentClockZone({ timezone: 'America/New_York', utc_offset_minutes: -300 })
    )!
    const winter = nextFirstRun(
      pick({ time: '09:00' }),
      Date.parse('2026-11-19T00:00:00Z'),
      agentClockZone({ timezone: 'America/New_York', utc_offset_minutes: -300 })
    )!

    expect(summer.at.toISOString()).toBe('2026-07-01T13:00:00.000Z')
    expect(winter.at.toISOString()).toBe('2026-11-19T14:00:00.000Z')
  })
})
