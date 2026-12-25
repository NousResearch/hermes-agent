import type { ModelOptionProvider, ProviderUsageAccount } from '@hermes/shared'
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { accountResetMs } from '@/lib/provider-limit'

import { ProviderStatusChip } from './provider-status-chip'

const NOW = Date.parse('2026-10-05T15:00:00Z')
const iso = (minutes: number) => new Date(NOW + minutes * 60_000).toISOString()

const account = (index: number, limited: boolean): ProviderUsageAccount & { label: string } => ({
  id: String(index),
  label: `Subscription ${index + 1}`,
  state: limited ? 'limited' : 'ready',
  resets_at: limited ? iso(30 + index) : null,
  windows: [{ label: 'Session', used_percent: limited ? 100 : 20, resets_at: iso(30 + index) }]
})

const provider = (accounts: ProviderUsageAccount[]): ModelOptionProvider => ({
  slug: 'openai-codex',
  name: 'OpenAI Codex',
  models: ['gpt-5.4'],
  // An older single-account observation must never become a pool-wide percentage.
  usage: { windows: [{ label: 'Session', used_percent: 100, resets_at: iso(30) }], accounts }
})

const view = (row: ModelOptionProvider) => (
  <I18nProvider configClient={null} initialLocale="en">
    <ProviderStatusChip provider={row} />
  </I18nProvider>
)

afterEach(() => vi.useRealTimers())

it('keeps a mixed pool usable and exposes each account rather than a provider-wide empty gauge', async () => {
  vi.spyOn(Date, 'now').mockReturnValue(NOW)
  const accounts = Array.from({ length: 10 }, (_, i) => account(i, i === 0))
  const row = provider(accounts)
  const { container } = render(view(row))
  const chip = screen.getByText('1/10 accounts limited')

  expect(screen.queryByText(/Limited until|0% left/)).toBeNull()
  expect(container.querySelector('[aria-hidden]')).toBeNull()
  expect(accountResetMs(row, NOW)).toBeNull()
  fireEvent.pointerMove(chip, { pointerType: 'mouse' })
  const tip = await screen.findByRole('tooltip')

  for (const entry of accounts) {
    expect(within(tip).getByText(entry.label)).toBeTruthy()
  }

  expect(tip.textContent).toContain('Limited until')
  expect(tip.textContent).toContain('80% left')
  // The bar is visual only; the exact state stays in text for screen readers.
  expect(tip.querySelectorAll('span[aria-hidden="true"]')).toHaveLength(accounts.length)
})

it('only presents a pool-wide wall when every account is limited, preserving unknown and expired states', () => {
  vi.spyOn(Date, 'now').mockReturnValue(NOW)
  const accounts = Array.from({ length: 10 }, (_, i) => account(i, true))
  const { rerender } = render(view(provider(accounts)))

  expect(screen.getByText(/Limited until/)).toBeTruthy()
  // Usage reporting never turns into a model-selection gate.
  expect(accountResetMs(provider(accounts), NOW)).toBeNull()

  accounts[9] = { ...accounts[9]!, state: 'unknown', windows: [], resets_at: null }
  rerender(view(provider([...accounts])))
  expect(screen.getByText('9/10 accounts limited')).toBeTruthy()
  expect(screen.queryByText(/Limited until/)).toBeNull()

  vi.spyOn(Date, 'now').mockReturnValue(NOW + 60 * 60_000)
  rerender(view(provider([...accounts])))
  expect(screen.getByText('10 accounts')).toBeTruthy()
  expect(screen.queryByText(/Limited until|accounts limited/)).toBeNull()
})

const lastKnownRow = (usedPercent: number, resetInMs: number, asOfAgoMs = 2 * 60_000): ModelOptionProvider => {
  const now = Date.now()

  return {
    slug: 'openrouter',
    name: 'OpenRouter',
    models: ['m'],
    usage: {
      windows: [],
      last_known: {
        as_of: new Date(now - asOfAgoMs).toISOString(),
        expires_at: new Date(now + 6 * 3_600_000).toISOString(),
        reason: 'throttled',
        retry_at: new Date(now + 10 * 60_000).toISOString(),
        windows: [{ label: 'API key quota', used_percent: usedPercent, resets_at: new Date(now + resetInMs).toISOString() }]
      }
    } as ModelOptionProvider['usage']
  }
}

it('an open picker drops a past reading the moment its window resets and keeps its age current', () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] })
  const { container, rerender } = render(view(lastKnownRow(92, 3_600_000)))

  expect(screen.getByText('8% left as of 2 min. ago')).toBeTruthy()
  fireEvent.pointerMove(screen.getByText(/8% left/), { pointerType: 'mouse' })
  act(() => void vi.advanceTimersByTime(1_000))
  // One sentence per fact: never a doubled point after the abbreviated relative time.
  expect(screen.getByRole('tooltip').textContent).toContain(
    'Last read 2 min. ago, not live. Usage reads are rate limited (next try in 10 min.)'
  )

  // A reading whose window resets at +450 ms, re-rendered: it goes at the reset with no new catalog.
  const resetting = lastKnownRow(92, 450)
  rerender(view(resetting))
  rerender(view(resetting))
  expect(screen.getByText('8% left as of 2 min. ago')).toBeTruthy()
  act(() => void vi.advanceTimersByTime(812))
  expect(container.textContent).not.toContain('8% left')

  // A new reading renders against the current clock and its age moves while the picker stays open.
  rerender(view(lastKnownRow(92, 3_600_000)))
  expect(screen.getByText('8% left as of 2 min. ago')).toBeTruthy()
  // Each tick re-arms on its own render, so step through them as a mounted picker would.
  for (let tick = 0; tick < 6; tick++) {
    act(() => void vi.advanceTimersByTime(30_000))
  }

  expect(screen.getByText('8% left as of 5 min. ago')).toBeTruthy()
})

it('shows a single login with plenty left, without warning that it is close to its limit', async () => {
  vi.spyOn(Date, 'now').mockReturnValue(NOW)
  render(view({ ...provider([]), usage: { windows: [{ label: 'Weekly', used_percent: 8, resets_at: null }] } }))
  fireEvent.pointerMove(screen.getByText('92% left'), { pointerType: 'mouse' })
  const tip = await screen.findByRole('tooltip')

  expect(tip.textContent).toContain('Weekly: 92% left')
  expect(tip.textContent).not.toContain('close to its usage limit')
})

it('drops a live window at reset without a new catalog or an unrelated render', () => {
  vi.useFakeTimers({ now: NOW, toFake: ['setTimeout', 'clearTimeout', 'Date'] })
  const { container } = render(
    view({
      ...provider([]),
      usage: {
        windows: [
          { label: 'Session', used_percent: 92, resets_at: iso(1) },
          { label: 'Weekly', used_percent: 85, resets_at: iso(2) }
        ]
      }
    })
  )

  expect(container.textContent).toContain('8% left')
  act(() => void vi.advanceTimersByTime(61_000))
  expect(container.textContent).toContain('15% left')
  act(() => void vi.advanceTimersByTime(60_000))
  expect(container.textContent).toBe('')
})


it('keeps the tooltip in wire order while the chip shows the tightest window', () => {
  vi.useFakeTimers({ now: NOW, toFake: ['setTimeout', 'clearTimeout', 'Date'] })
  const { container } = render(
    view({
      ...provider([]),
      usage: {
        windows: [
          { label: 'Fixture A · short', used_percent: 90, resets_at: null },
          { label: 'Fixture Z · short', used_percent: 90, resets_at: iso(30) },
          { label: 'Fixture B · long', used_percent: 85, resets_at: iso(60) },
          { label: 'Fixture C · expired', used_percent: 100, resets_at: iso(-5) },
          { label: 'Fixture D · broken', used_percent: Number.NaN, resets_at: iso(30) }
        ]
      }
    })
  )

  // Equal remaining: the dated reset wins over the undated first row, so the chip names a reset.
  expect(container.textContent).toMatch(/10% left · resets/)
  fireEvent.pointerMove(screen.getByText(/10% left/), { pointerType: 'mouse' })
  act(() => void vi.advanceTimersByTime(1_000))
  const tip = screen.getByRole('tooltip').textContent ?? ''

  // Tooltip keeps wire order and drops the expired and non-finite rows.
  expect(tip.indexOf('Fixture A · short')).toBeGreaterThan(-1)
  expect(tip.indexOf('Fixture A · short')).toBeLessThan(tip.indexOf('Fixture Z · short'))
  expect(tip.indexOf('Fixture Z · short')).toBeLessThan(tip.indexOf('Fixture B · long'))
  expect(tip).not.toContain('Fixture C · expired')
  expect(tip).not.toContain('Fixture D · broken')
})

it('keeps the last-known tooltip in wire order while the chip shows the tightest window', async () => {
  const now = Date.now()
  const row: ModelOptionProvider = {
    slug: 'fixture',
    name: 'Fixture',
    models: ['fixture-model'],
    usage: {
      windows: [],
      last_known: {
        as_of: new Date(now - 2 * 60_000).toISOString(),
        expires_at: new Date(now + 6 * 3_600_000).toISOString(),
        reason: 'throttled',
        retry_at: new Date(now + 10 * 60_000).toISOString(),
        windows: [
          { label: 'Fixture A · long', used_percent: 85, resets_at: new Date(now + 60 * 60_000).toISOString() },
          { label: 'Fixture B · short', used_percent: 90, resets_at: new Date(now + 30 * 60_000).toISOString() },
          { label: 'Fixture C · expired', used_percent: 100, resets_at: new Date(now - 60_000).toISOString() },
          { label: 'Fixture D · broken', used_percent: Number.NaN, resets_at: new Date(now + 30 * 60_000).toISOString() }
        ]
      }
    }
  }

  const { container } = render(view(row))

  // The wire-first row leaves more, so the chip must come from the tighter second row.
  expect(container.textContent).toContain('10% left as of')
  fireEvent.pointerMove(screen.getByText(/10% left as of/), { pointerType: 'mouse' })
  const tip = (await screen.findByRole('tooltip')).textContent ?? ''

  expect(tip.indexOf('Fixture A · long')).toBeGreaterThan(-1)
  expect(tip.indexOf('Fixture A · long')).toBeLessThan(tip.indexOf('Fixture B · short'))
  expect(tip).not.toContain('Fixture C · expired')
  expect(tip).not.toContain('Fixture D · broken')
})

it('keeps one wake pending through a monthly reset beyond the browser timeout cap', () => {
  vi.useFakeTimers({ now: NOW, toFake: ['setTimeout', 'clearTimeout', 'Date'] })
  const month = 30 * 24 * 60 * 60_000
  const { container } = render(
    view({
      ...provider([]),
      usage: { windows: [{ label: 'Monthly', used_percent: 92, resets_at: new Date(NOW + month).toISOString() }] }
    })
  )

  act(() => void vi.advanceTimersByTime(2_147_483_000))
  expect(container.textContent).toContain('8% left')
  expect(vi.getTimerCount()).toBe(1)
  act(() => void vi.advanceTimersByTime(month - 2_147_483_000 - 1))
  expect(container.textContent).toContain('8% left')
  act(() => void vi.advanceTimersByTime(100))
  expect(container.textContent).toBe('')
  expect(vi.getTimerCount()).toBe(0)
})
