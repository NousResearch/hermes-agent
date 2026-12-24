// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import type { AnalyticsResponse } from '@/types/hermes'

import { UsageTokenChart } from './usage-token-chart'

import { UsagePanel } from './index'

afterEach(cleanup)

it('includes cached input in totals, models and the same daily chart without double-counting reasoning', () => {
  const usage: AnalyticsResponse = {
    by_model: [
      {
        model: 'step-5',
        input_tokens: 100,
        cache_read_tokens: 800,
        cache_write_tokens: 50,
        output_tokens: 20,
        estimated_cost: 0,
        sessions: 1,
        api_calls: 2
      }
    ],
    daily: [
      {
        day: '2026-12-12',
        input_tokens: 100,
        cache_read_tokens: 800,
        cache_write_tokens: 50,
        output_tokens: 20,
        reasoning_tokens: 10,
        actual_cost: 0,
        estimated_cost: 0,
        sessions: 1,
        api_calls: 2
      }
    ],
    period_days: 7,
    skills: {
      summary: { distinct_skills_used: 0, total_skill_actions: 0, total_skill_edits: 0, total_skill_loads: 0 },
      top_skills: []
    },
    totals: {
      total_input: 100,
      total_cache_read: 800,
      total_cache_write: 50,
      total_output: 20,
      total_reasoning: 10,
      total_sessions: 1,
      total_api_calls: 2,
      total_actual_cost: 0,
      total_estimated_cost: 0
    }
  }
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <UsagePanel error="" loading={false} onRefresh={vi.fn()} period={7} usage={usage} />
    </I18nProvider>
  )

  expect(screen.getByText('950 / 20')).toBeTruthy()
  expect(screen.getByText('970')).toBeTruthy()
  const chart = screen.getByRole('img', { name: 'Daily tokens' })
  const uncached = chart.querySelector<HTMLElement>('[data-token-kind="input"]')!
  const cached = chart.querySelector<HTMLElement>('[data-token-kind="cached"]')!
  const write = chart.querySelector<HTMLElement>('[data-token-kind="write"]')!
  const output = chart.querySelector<HTMLElement>('[data-token-kind="output"]')!
  expect(new Set([uncached.className, cached.className, write.className, output.className]).size).toBe(4)
  expect(Number.parseFloat(cached.style.height)).toBeGreaterThan(Number.parseFloat(uncached.style.height))
  expect(chart.textContent).toContain('cache read')
  expect(chart.querySelector('[title]')?.getAttribute('title')).toContain('cache read 800')
  expect(chart.querySelector('[title]')?.getAttribute('title')).toContain('cache write 50')
})

it('keeps uncached-only and zero-activity days on a finite shared scale with older backend rows', () => {
  const row = {
    actual_cost: 0,
    api_calls: 1,
    cache_read_tokens: 0,
    estimated_cost: 0,
    input_tokens: 80,
    output_tokens: 20,
    reasoning_tokens: 0,
    sessions: 1
  }
  const { container } = render(
    <I18nProvider configClient={null} initialLocale="en">
      <UsageTokenChart
        daily={[
          { ...row, day: '2026-12-11' },
          { ...row, day: '2026-12-12', input_tokens: 0, output_tokens: 0 }
        ]}
      />
    </I18nProvider>
  )
  const bars = container.querySelectorAll<HTMLElement>('[data-token-kind]')
  expect([...bars].map(bar => Number.parseFloat(bar.style.height))).toEqual([80, 0, 0, 20, 0, 0, 0, 0])
  expect(screen.getByRole('img', { name: 'Daily tokens' }).getAttribute('aria-describedby')).toBeTruthy()
})
