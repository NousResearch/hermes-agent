import type { ModelOptionProvider, ProviderUsageWindow } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { accountResetMs, lastKnownUsage, modelResetMs, tightestUsageWindow, usageWindows } from './provider-limit'

const NOW = Date.parse('2026-10-05T15:00:00Z')
const iso = (minutes: number) => new Date(NOW + minutes * 60_000).toISOString()

const provider = (limit: ModelOptionProvider['limit']): ModelOptionProvider => ({
  slug: 'fixture',
  name: 'Fixture',
  models: ['fixture-model'],
  limit
})

const usageProvider = (windows: ProviderUsageWindow[]): ModelOptionProvider => ({
  ...provider(null),
  usage: { windows }
})

describe('provider limits', () => {
  it('reports an account-wide limit until its reset, then clears without a refetch', () => {
    const limited = provider({ scope: 'account', resets_at: iso(30) })

    expect(accountResetMs(limited, NOW)).toBe(NOW + 30 * 60_000)
    expect(modelResetMs(limited, 'fixture-model', NOW)).toBeNull()
    expect(accountResetMs(limited, NOW + 31 * 60_000)).toBeNull()
  })

  it('tags only the cooled-down models, each until its own reset', () => {
    const limited = provider({ scope: 'models', models: { 'fixture-model': iso(10) } })

    expect(accountResetMs(limited, NOW)).toBeNull()
    expect(modelResetMs(limited, 'fixture-model', NOW)).toBe(NOW + 10 * 60_000)
    expect(modelResetMs(limited, 'other-fixture', NOW)).toBeNull()
    expect(accountResetMs(limited, NOW + 11 * 60_000)).toBeNull()
  })

  it('keeps the tooltip list in wire order and picks the tightest window separately', () => {
    const windows = usageWindows(
      usageProvider([
        { label: 'Fixture B · long', used_percent: 39, resets_at: iso(60 * 24) },
        { label: 'Fixture A · short', used_percent: 92.4, resets_at: iso(90) },
        { label: 'Fixture C · expired', used_percent: 99, resets_at: iso(-5) }
      ]),
      NOW
    )

    expect(windows?.map(w => [w.label, w.remaining])).toEqual([
      ['Fixture B · long', 61],
      ['Fixture A · short', 8]
    ])
    expect(tightestUsageWindow(windows ?? [])?.label).toBe('Fixture A · short')
  })

  it('drops expired and non-finite windows from both the list and the tightest pick', () => {
    const windows = usageWindows(
      usageProvider([
        { label: 'Fixture A · long', used_percent: 50, resets_at: iso(120) },
        { label: 'Fixture B · expired', used_percent: 100, resets_at: iso(-1) },
        { label: 'Fixture C · broken', used_percent: Number.NaN, resets_at: iso(30) },
        { label: 'Fixture D · short', used_percent: 90, resets_at: null }
      ]),
      NOW
    )

    expect(windows?.map(w => w.label)).toEqual(['Fixture A · long', 'Fixture D · short'])
    expect(tightestUsageWindow(windows ?? [])?.label).toBe('Fixture D · short')
  })

  it('breaks tightest ties by dated reset before undated, then earliest reset, then label', () => {
    // Least remaining wins even against an earlier reset.
    expect(
      tightestUsageWindow(
        usageWindows(
          usageProvider([
            { label: 'Fixture A · short', used_percent: 90, resets_at: iso(15) },
            { label: 'Fixture B · short', used_percent: 95, resets_at: null }
          ]),
          NOW
        ) ?? []
      )?.label
    ).toBe('Fixture B · short')

    // Equal remaining: a dated reset beats an undated one, regardless of wire order or label.
    expect(
      tightestUsageWindow(
        usageWindows(
          usageProvider([
            { label: 'Fixture A · short', used_percent: 90, resets_at: null },
            { label: 'Fixture Z · short', used_percent: 90, resets_at: iso(300) }
          ]),
          NOW
        ) ?? []
      )?.label
    ).toBe('Fixture Z · short')

    // Equal remaining: the earlier dated reset wins, regardless of wire order.
    expect(
      tightestUsageWindow(
        usageWindows(
          usageProvider([
            { label: 'Fixture B · short', used_percent: 90, resets_at: iso(120) },
            { label: 'Fixture A · short', used_percent: 90, resets_at: iso(60) }
          ]),
          NOW
        ) ?? []
      )?.label
    ).toBe('Fixture A · short')

    // Equal remaining and reset: label order decides.
    expect(
      tightestUsageWindow(
        usageWindows(
          usageProvider([
            { label: 'Fixture B · short', used_percent: 90, resets_at: iso(60) },
            { label: 'Fixture A · short', used_percent: 90, resets_at: iso(60) }
          ]),
          NOW
        ) ?? []
      )?.label
    ).toBe('Fixture A · short')
  })

  it('keeps last-known windows in wire order and picks its tightest window separately', () => {
    const last = lastKnownUsage(
      {
        ...provider(null),
        usage: {
          windows: [],
          last_known: {
            as_of: iso(-2),
            expires_at: iso(60 * 6),
            reason: 'throttled',
            retry_at: iso(10),
            windows: [
              { label: 'Fixture A · long', used_percent: 85, resets_at: iso(120) },
              { label: 'Fixture B · short', used_percent: 90, resets_at: iso(60) },
              { label: 'Fixture C · expired', used_percent: 100, resets_at: iso(-5) },
              { label: 'Fixture D · broken', used_percent: Number.NaN, resets_at: iso(30) }
            ]
          }
        }
      },
      NOW
    )

    expect(last?.windows.map(w => w.label)).toEqual(['Fixture A · long', 'Fixture B · short'])
    expect(tightestUsageWindow(last?.windows ?? [])?.label).toBe('Fixture B · short')
  })
})
