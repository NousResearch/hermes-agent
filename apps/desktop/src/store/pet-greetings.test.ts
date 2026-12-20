// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { DEFAULT_PET_GREETINGS, hasGreetedToday, markGreetedToday, pickPetGreeting } from './pet-greetings'

describe('DEFAULT_PET_GREETINGS', () => {
  it('is a 12+ line curated pool across every subset, all non-empty', () => {
    const all = Object.values(DEFAULT_PET_GREETINGS).flat()
    expect(all.length).toBeGreaterThanOrEqual(12)
    for (const line of all) {
      expect(line.trim().length).toBeGreaterThan(0)
    }
  })
})

describe('pickPetGreeting', () => {
  afterEach(() => {
    window.localStorage.clear()
  })

  it('picks from the morning subset on a first open before noon', () => {
    const pick = pickPetGreeting({ firstOpenOfDay: true, hour: 9, sessionBusy: false })
    expect(DEFAULT_PET_GREETINGS.firstOpenMorning).toContain(pick)
  })

  it('picks from the afternoon subset on a first open at 14:00', () => {
    const pick = pickPetGreeting({ firstOpenOfDay: true, hour: 14, sessionBusy: false })
    expect(DEFAULT_PET_GREETINGS.firstOpenAfternoon).toContain(pick)
  })

  it('picks from the evening subset on a first open late at night', () => {
    const pick = pickPetGreeting({ firstOpenOfDay: true, hour: 23, sessionBusy: false })
    expect(DEFAULT_PET_GREETINGS.firstOpenEvening).toContain(pick)
  })

  it('picks from the busy subset when the agent is working (not a first open)', () => {
    const pick = pickPetGreeting({ firstOpenOfDay: false, hour: 9, sessionBusy: true })
    expect(DEFAULT_PET_GREETINGS.busy).toContain(pick)
  })

  it('picks from the general subset otherwise', () => {
    const pick = pickPetGreeting({ firstOpenOfDay: false, hour: 9, sessionBusy: false })
    expect(DEFAULT_PET_GREETINGS.general).toContain(pick)
  })

  it('never repeats the previous line across consecutive opens', () => {
    let prev = ''
    for (let i = 0; i < 20; i++) {
      const pick = pickPetGreeting({ firstOpenOfDay: false, hour: 9, sessionBusy: false })
      expect(pick).not.toBe(prev)
      prev = pick
    }
  })

  it('honors a custom pool and survives a one-line subset', () => {
    const pool = { firstOpenMorning: ['only morning'], firstOpenAfternoon: [], firstOpenEvening: [], busy: [], general: [] }
    expect(pickPetGreeting({ firstOpenOfDay: true, hour: 9, sessionBusy: false }, pool)).toBe('only morning')
  })
})

describe('first-open-of-day tracking', () => {
  afterEach(() => {
    window.localStorage.clear()
  })

  it('reports false before the first mark, true after, and false the next day', () => {
    const today = new Date(2026, 11, 18, 10)
    const tomorrow = new Date(2026, 11, 19, 10)

    expect(hasGreetedToday(today)).toBe(false)
    markGreetedToday(today)
    expect(hasGreetedToday(today)).toBe(true)
    expect(hasGreetedToday(tomorrow)).toBe(false)
  })
})