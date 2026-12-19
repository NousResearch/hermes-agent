// @vitest-environment jsdom
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { SharedMetricsRequester } from '@/store/shared-metrics'

const { en } = await import('@/i18n/en')
const { ProviderDataUse } = await import('./provider-data-use')

const copy = en.sharedMetrics.dataUse

function backend(routes: unknown): SharedMetricsRequester {
  return (async (method: string) => {
    if (method === 'privacy.data_use') {
      return { routes }
    }

    throw new Error(`unexpected ${method}`)
  }) as SharedMetricsRequester
}

const unknown = { state: 'unknown', source: null, days: null }

afterEach(cleanup)

describe('ProviderDataUse', () => {
  it('keeps the contributor warning and shows the documented training row apart from usage stats', async () => {
    render(
      <ProviderDataUse
        request={backend([
          {
            provider: 'meta-ai',
            model: 'muse-spark-1.3-contributor',
            verified: true,
            training: { state: 'trains', source: 'https://dev.meta.ai/docs/pricing-rate-limits', days: null },
            retention: unknown,
            controls_url: null,
            warning: 'CONTRIBUTOR TIER — TRAINS ON YOUR DATA'
          }
        ])}
      />
    )

    const route = await screen.findByText('meta-ai · muse-spark-1.3-contributor')
    const panel = route.closest('[data-slot="provider-data-use-route"]') as HTMLElement

    expect(screen.getByText(copy.intro)).toBeTruthy()
    expect(within(panel).getByText(copy.trains)).toBeTruthy()
    expect(within(panel).getByText(copy.unknown)).toBeTruthy()
    expect(within(panel).getByRole('note').textContent).toContain('TRAINS ON YOUR DATA')
    expect(within(panel).getByText(copy.source).closest('a')?.getAttribute('href')).toBe(
      'https://dev.meta.ai/docs/pricing-rate-limits'
    )
  })

  it('gives a custom endpoint no badge: unknown rows, no policy link', async () => {
    render(
      <ProviderDataUse
        request={backend([
          { provider: 'custom', model: 'local-model', verified: false, training: unknown, retention: unknown }
        ])}
      />
    )

    const route = await screen.findByText('custom · local-model')
    const panel = route.closest('[data-slot="provider-data-use-route"]') as HTMLElement

    expect(panel.getAttribute('data-route-verified')).toBe('false')
    expect(within(panel).getByText(copy.unverified)).toBeTruthy()
    expect(within(panel).getAllByText(copy.unknown)).toHaveLength(2)
    expect(within(panel).queryByText(copy.notByDefault)).toBeNull()
    expect(panel.querySelector('a')).toBeNull()
  })
})
