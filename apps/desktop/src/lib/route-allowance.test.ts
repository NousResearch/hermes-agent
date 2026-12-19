import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { nextAllowanceResetMs, routeAllowance } from './route-allowance'

const NOW = Date.parse('2026-12-13T12:00:00Z')

function catalog(provider: string, rows: Partial<ModelOptionProvider>[]): ModelOptionsResult {
  return {
    provider,
    providers: rows.map(row => ({ name: row.slug ?? '', slug: '', ...row }))
  } as ModelOptionsResult
}

const codex: Partial<ModelOptionProvider> = {
  name: 'OpenAI Codex',
  slug: 'openai-codex',
  usage: {
    windows: [
      { label: 'Session', resets_at: '2026-12-13T14:00:00Z', used_percent: 12 },
      { label: 'Weekly', resets_at: '2026-12-01T00:00:00Z', used_percent: 90 }
    ]
  }
}

describe('routeAllowance', () => {
  it("reads the session route's own row, never another provider's allowance", () => {
    const options = catalog('openai-codex', [
      {
        name: 'Nous',
        plan_usage: {
          gauges: [{ label: 'day', left_fraction: 0.1, style: 'red' }],
          kind: 'usage_window'
        },
        slug: 'nous'
      },
      codex
    ])

    // The weekly window's reset has passed, so it is no longer a current figure.
    expect(routeAllowance(options, NOW)).toEqual({
      provider: 'OpenAI Codex',
      state: 'live',
      windows: [
        {
          id: 'Session',
          resetsAtMs: Date.parse('2026-12-13T14:00:00Z'),
          usedFraction: 0.12
        }
      ]
    })
  })

  it('does not guess a missing, conflicting or duplicate route from another current row', () => {
    const other = { ...codex, is_current: true }

    expect(routeAllowance(catalog('openrouter', [other]), NOW)).toBeUndefined()
    expect(routeAllowance(catalog('openai-codex', [codex, codex]), NOW)).toBeUndefined()
    expect(routeAllowance(catalog('', [other, other]), NOW)).toBeUndefined()
    expect(routeAllowance(catalog('', [other]), NOW)?.state).toBe('live')
  })

  it('shows no allowance for a route that has none', () => {
    const unmetered = [
      catalog('custom:local', [{ is_user_defined: true, name: 'Local', slug: 'custom:local' }, codex]),
      catalog('openrouter', [{ name: 'OpenRouter', slug: 'openrouter' }]),
      // A pool: which login serves the next turn is not known here.
      catalog('openai-codex', [
        {
          ...codex,
          usage: {
            accounts: [{ id: 'a', state: 'ready', windows: [] }],
            windows: []
          }
        }
      ]),
      catalog('nous', [
        {
          slug: 'nous',
          plan_usage: { kind: 'usage_window', gauges: [{ label: 'day', left_fraction: 0.2, style: 'red' }] },
          usage: { accounts: [{ id: 'a', state: 'ready', windows: [] }] }
        }
      ]),
      // An on-demand provider the picker has not read yet.
      catalog('openai-codex', [{ ...codex, usage: { on_demand: true } }]),
      undefined
    ]

    for (const options of unmetered) {
      expect(routeAllowance(options, NOW)).toBeUndefined()
    }
  })

  it('returns a throttled refresh as a dated last reading, never as live, and drops it once its windows reset', () => {
    const lastKnown = {
      as_of: '2026-12-13T11:52:00Z',
      expires_at: '2026-12-13T17:52:00Z',
      reason: 'throttled' as const,
      retry_at: '2026-12-13T12:08:00Z',
      windows: [{ label: 'Session', resets_at: '2026-12-13T14:00:00Z', used_percent: 20 }]
    }

    const options = catalog('openai-codex', [{ ...codex, usage: { last_known: lastKnown, windows: [] } }])

    expect(routeAllowance(options, NOW)).toEqual({
      asOfMs: Date.parse('2026-12-13T11:52:00Z'),
      expiresAtMs: Date.parse('2026-12-13T17:52:00Z'),
      provider: 'OpenAI Codex',
      reason: 'throttled',
      retryAtMs: Date.parse('2026-12-13T12:08:00Z'),
      state: 'stale',
      windows: [{ id: 'Session', resetsAtMs: Date.parse('2026-12-13T14:00:00Z'), usedFraction: 0.2 }]
    })
    expect(routeAllowance(options, Date.parse('2026-12-13T14:00:01Z'))).toBeUndefined()
  })

  it('drops a last reading at its expiry even while a weekly window is still open, and wakes then', () => {
    const lastKnown = {
      as_of: '2026-12-13T05:00:00Z',
      expires_at: '2026-12-13T11:00:00Z',
      reason: 'throttled' as const,
      retry_at: '2026-12-13T12:08:00Z',
      windows: [{ label: 'Week', resets_at: '2026-12-18T00:00:00Z', used_percent: 40 }]
    }

    const options = catalog('openai-codex', [{ ...codex, usage: { last_known: lastKnown, windows: [] } }])
    const before = routeAllowance(options, Date.parse('2026-12-13T10:00:00Z'))

    expect(before?.state).toBe('stale')
    expect(nextAllowanceResetMs(before)).toBe(Date.parse('2026-12-13T11:00:00Z'))
    // 7 h after the reading: past the 6 h bound, gone without waiting for a new catalog.
    expect(routeAllowance(options, Date.parse('2026-12-13T12:00:00Z'))).toBeUndefined()
  })

  it('says unavailable instead of drawing a gauge when the backend could not read usage', () => {
    expect(routeAllowance(catalog('openai-codex', [{ ...codex, usage: { unavailable: true } }]), NOW)).toEqual({
      provider: 'OpenAI Codex',
      state: 'unavailable'
    })
  })
})
