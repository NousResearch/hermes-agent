import { describe, expect, it } from 'vitest'

import {
  INTERRUPT_STOPPED_BY_USER,
  INTERRUPT_UNKNOWN_REASON,
  isReasonlessInterruptText,
  isUserStopInterruptText
} from './interrupt-reason'

describe('interrupt reason text', () => {
  it('uses the shared unknown fallback sentence', () => {
    expect(INTERRUPT_UNKNOWN_REASON).toBe(
      'Operation interrupted: the turn stopped before a reason was recorded.'
    )
  })

  it('exports the plain user-stop notice copy', () => {
    expect(INTERRUPT_STOPPED_BY_USER).toBe('Operation interrupted: stopped by user.')
  })

  it('recognizes only the user-stop copy as user-stop text', () => {
    expect(isUserStopInterruptText('Operation interrupted: stopped by user.')).toBe(true)
    expect(isUserStopInterruptText('Operation interrupted: stopped for a new user message.')).toBe(true)
    expect(isUserStopInterruptText('Operation interrupted: system stop (gateway shutdown).')).toBe(false)
    expect(isUserStopInterruptText('Partial answer')).toBe(false)
    expect(isUserStopInterruptText(null)).toBe(false)
  })

  it('treats the wait sentinel and bare placeholders as reasonless', () => {
    expect(isReasonlessInterruptText('Operation interrupted: waiting for model response (1.2s elapsed).')).toBe(true)
    expect(isReasonlessInterruptText('Operation interrupted.')).toBe(true)
    expect(isReasonlessInterruptText('Operation interrupted')).toBe(true)
    expect(isReasonlessInterruptText('  ')).toBe(true)
    expect(isReasonlessInterruptText('')).toBe(true)
  })

  it('keeps reasoned interrupt lines and ordinary prose', () => {
    expect(isReasonlessInterruptText('Operation interrupted: system stop (gateway shutdown).')).toBe(false)
    expect(isReasonlessInterruptText('Operation interrupted: stopped by user.')).toBe(false)
    expect(isReasonlessInterruptText('Here is what I found before Stop.')).toBe(false)
    expect(isReasonlessInterruptText(null)).toBe(false)
  })
})
