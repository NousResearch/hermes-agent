import { afterEach, describe, expect, it } from 'vitest'

import { notePetAsk, PET_ASK_MAX_PENDING, resetPetAsks, takePetAsk } from './pet-ask'

describe('pet-ask registry', () => {
  afterEach(() => {
    resetPetAsks()
  })

  it('takes a noted task id exactly once', () => {
    notePetAsk('btw_1')

    expect(takePetAsk('btw_1')).toBe(true)
    expect(takePetAsk('btw_1')).toBe(false)
  })

  it('ignores ids that were never noted, and blank ids', () => {
    expect(takePetAsk('btw_unknown')).toBe(false)
    expect(takePetAsk('   ')).toBe(false)

    notePetAsk('  ')

    expect(takePetAsk('')).toBe(false)
  })

  it('re-noting an id keeps a single entry', () => {
    notePetAsk('btw_1')
    notePetAsk('btw_1')
    notePetAsk('btw_2')

    expect(takePetAsk('btw_1')).toBe(true)
    expect(takePetAsk('btw_1')).toBe(false)
    expect(takePetAsk('btw_2')).toBe(true)
  })

  it('bounds the registry: an answer that never lands cannot leak entries', () => {
    for (let i = 0; i <= PET_ASK_MAX_PENDING; i++) {
      notePetAsk(`btw_${i}`)
    }

    // The bound evicted the oldest; the newest is still pending.
    expect(takePetAsk('btw_0')).toBe(false)
    expect(takePetAsk(`btw_${PET_ASK_MAX_PENDING}`)).toBe(true)
  })
})