import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  appBranding,
  brandMarketName,
  brandName,
  brandShortName,
  brandText,
  brandTranslations,
  brandingSignature,
  DEFAULT_BRANDING
} from './branding'

const setBranding = (value: unknown) => {
  Object.defineProperty(window, '__HERMES_BRANDING__', {
    configurable: true,
    writable: true,
    value
  })
}

beforeEach(() => {
  vi.stubGlobal('window', {})
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('runtime branding', () => {
  it('keeps upstream defaults when no branding payload is injected', () => {
    expect(appBranding()).toEqual(DEFAULT_BRANDING)
    expect(brandText('Welcome to Hermes Agent — Hermes Market')).toBe('Welcome to Hermes Agent — Hermes Market')
    expect(brandText('Run hermes status in hermes_cli')).toBe('Run hermes status in hermes_cli')
  })

  it('brands customer copy while leaving lowercase commands intact', () => {
    setBranding({ name: 'Acme Agent', shortName: 'Acme', marketName: 'Acme Market', website: 'https://acme.example' })
    expect(brandName()).toBe('Acme Agent')
    expect(brandShortName()).toBe('Acme')
    expect(brandMarketName()).toBe('Acme Market')
    expect(brandText('Welcome to Hermes Agent — Hermes Market')).toBe('Welcome to Acme Agent — Acme Market')
    expect(brandText("Hermes couldn't start; run hermes webapp")).toBe("Acme couldn't start; run hermes webapp")
    expect(brandingSignature()).toContain('Acme Market')
  })

  it('wraps functions and nested translation trees', () => {
    setBranding({ name: 'Plopi', shortName: 'Plopi', marketName: 'Plopi Market' })
    const tree = brandTranslations({
      title: 'Hermes Market',
      count: (n: number) => `Hermes found ${n} issue${n === 1 ? '' : 's'}`,
      nested: [{ eyebrow: 'Hermes Agent' }]
    })
    expect(tree.title).toBe('Plopi Market')
    expect(tree.count(2)).toBe('Plopi found 2 issues')
    expect(tree.nested[0].eyebrow).toBe('Plopi')
  })

  it('fills missing payload fields from defaults', () => {
    setBranding({ shortName: 'Acme' })
    expect(appBranding()).toEqual({
      name: 'Hermes Agent',
      shortName: 'Acme',
      marketName: 'Acme Market',
      website: 'https://hermes-agent.nousresearch.com'
    })
  })
})
