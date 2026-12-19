import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

const hermesApi = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<object>()), hermesApi }))

import { refreshVisualProof } from '@/store/review-visual-proof'

import { ReviewVisualProof } from './visual-proof'

const receipt = (step: string, outcome: string, stale: null | string, regions: number[][] = []) => ({
  id: step,
  step,
  baseline: 'checkout',
  verdict: outcome === 'changed' ? 'FAIL' : 'REVIEW',
  outcome,
  regions,
  masks: [{ rect: [0, 0, 1280, 64], selector: null }],
  viewport: { width: 1280, height: 800 },
  reasons: outcome === 'inconclusive' ? ['rendering never stabilised'] : [],
  sha: 'abcdef1234567',
  stale
})

function renderProof() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ReviewVisualProof />
    </I18nProvider>
  )
}

describe('Review visual proof', () => {
  afterEach(() => {
    cleanup()
    hermesApi.mockReset()
    void refreshVisualProof(null)
  })

  it('shows the shifted control as a changed region and keeps the unstable capture inconclusive', async () => {
    hermesApi.mockResolvedValue({
      receipts: [
        receipt('pay button', 'changed', null, [[640, 312, 180, 48]]),
        receipt('loading spinner', 'inconclusive', null)
      ],
      summary: { changed: 1, inconclusive: 1, match: 0, stale: 0, total: 2 }
    })
    await refreshVisualProof('/repo')

    const { container } = renderProof()

    expect(hermesApi.mock.calls[0][0].path).toBe('/api/git/review/visual-proof?path=%2Frepo')
    expect(container.querySelector('[data-slot="review-visual-proof-summary"]')?.textContent).toBe(
      '1 Changed1 Inconclusive'
    )
    const rows = [...container.querySelectorAll('[data-slot="review-visual-proof-row"]')]
    expect(rows.map(row => row.getAttribute('data-outcome'))).toEqual(['changed', 'inconclusive'])
    const region = rows[0].querySelector('rect[data-kind="region"]')
    expect([region?.getAttribute('x'), region?.getAttribute('y')]).toEqual(['640', '312'])
    expect(rows[1].textContent).toContain('rendering never stabilised')
  })

  it('marks proof out of date once the files changed after the capture', async () => {
    hermesApi.mockResolvedValue({
      receipts: [receipt('pay button', 'changed', 'worktree', [[640, 312, 180, 48]])],
      summary: { changed: 0, inconclusive: 0, match: 0, stale: 1, total: 1 }
    })
    await refreshVisualProof('/repo')

    const { container } = renderProof()

    expect(container.querySelector('[data-slot="review-visual-proof-summary"]')?.textContent).toBe('Out of date')
    expect(container.querySelector('[data-stale="worktree"]')?.textContent).toContain(
      'Out of date: files changed after this capture'
    )
  })
})
