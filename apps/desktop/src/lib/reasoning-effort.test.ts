import { DEFAULT_REASONING_EFFORT, REASONING_EFFORT_VALUES } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n/catalog'

import {
  isThinkingEnabled,
  offeredEfforts,
  reasoningEffortClamp,
  reasoningEffortLabel,
  resolveReasoningEffort
} from './reasoning-effort'

describe('offeredEfforts', () => {
  const all = ['none', 'high', 'max', 'ultra', 'persistent'] as const

  it('drops persistent unless the route offers it', () => {
    expect(offeredEfforts(all, false)).toEqual(['none', 'high', 'max', 'ultra'])
    expect(offeredEfforts(all, true)).toEqual([...all])
  })
})

describe('reasoning-effort', () => {
  it('labels every level it claims to support', () => {
    for (const effort of REASONING_EFFORT_VALUES) {
      expect(reasoningEffortLabel(effort)).not.toBe('')
    }

    expect(reasoningEffortLabel('')).toBe('')
    // Unknown values pass through rather than silently reading as a real level.
    expect(reasoningEffortLabel('bogus')).toBe('bogus')
  })

  it('labels a route clamp from the gateway wire level only, never by inference', () => {
    expect(reasoningEffortLabel('ultra', 'max')).toBe('Ultra→Max')
    expect(reasoningEffortClamp('ultra', 'max')).toEqual({ effort: 'ultra', wire: 'max' })
    expect(reasoningEffortLabel('persistent', 'max')).toBe('Persistent→Max')
    expect(reasoningEffortLabel('persistent', 'persistent')).toBe('Persistent')
    expect(reasoningEffortClamp('persistent', 'persistent')).toBeNull()
    // Unknown ('' — not stamped yet / optimistic pick) or verbatim: plain label, no claim.
    expect(reasoningEffortLabel('ultra', '')).toBe('Ultra')
    expect(reasoningEffortLabel('ultra')).toBe('Ultra')
    expect(reasoningEffortLabel('high', 'high')).toBe('High')
    expect(reasoningEffortClamp('high', 'high')).toBeNull()
    expect(reasoningEffortClamp('none', '')).toBeNull()
  })

  it('treats empty as inherit and only `none` as off', () => {
    expect(isThinkingEnabled('none')).toBe(false)
    expect(isThinkingEnabled('high')).toBe(true)
    // Empty inherits the fallback, so an off fallback reads as off.
    expect(isThinkingEnabled('', 'none')).toBe(false)
    expect(isThinkingEnabled('', 'high')).toBe(true)
  })

  it('resolves a scale value: inherit, off, or clamp', () => {
    expect(resolveReasoningEffort('high')).toBe('high')
    // Empty inherits the profile default rather than snapping to medium.
    expect(resolveReasoningEffort('', 'ultra')).toBe('ultra')
    // Off selects nothing on the scale.
    expect(resolveReasoningEffort('none')).toBe('')
    expect(resolveReasoningEffort('bogus')).toBe(DEFAULT_REASONING_EFFORT)
  })
})

describe('reasoningEffortLabel copy', () => {
  it('reads the compact labels from the catalog it is given', () => {
    const ru = TRANSLATIONS.ru.shell.modelOptions.effortShort

    expect(reasoningEffortLabel('medium', undefined, ru)).toBe(ru.medium)
    expect(reasoningEffortLabel('ultra', 'max', ru)).toBe(`${ru.ultra}→${ru.max}`)
    expect(reasoningEffortLabel('persistent', 'max', ru)).toBe(`Постоянный→${ru.max}`)
    expect(ru.medium).not.toBe(TRANSLATIONS.en.shell.modelOptions.effortShort.medium)
  })
})
