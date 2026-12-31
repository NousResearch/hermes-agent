import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SHARED_METRICS_DOCS_URL } from '@/store/shared-metrics'

import { usageStatsCopy } from './usage-stats-copy'
import { UsageStatsDialog } from './usage-stats-dialog'

const copy = usageStatsCopy('en')
const originalDesktop = window.hermesDesktop

afterEach(() => {
  cleanup()
  window.hermesDesktop = originalDesktop
})

describe('UsageStatsDialog', () => {
  it('hands "See what’s shared" to the system browser instead of a blocked popup (HADESK-506)', () => {
    const openExternal = vi.fn()

    window.hermesDesktop = { ...originalDesktop, openExternal } as typeof window.hermesDesktop

    render(<UsageStatsDialog choose={vi.fn()} onClose={vi.fn()} reask={false} saving={false} />)

    const link = screen.getByRole('link', { name: copy.dialog.seeShared })

    expect(link.getAttribute('href')).toBe(SHARED_METRICS_DOCS_URL)

    fireEvent.click(link)

    expect(openExternal).toHaveBeenCalledWith(SHARED_METRICS_DOCS_URL)
  })

  it('puts Not now at the far left with the two equal answers together on the right (HADESK-1084)', () => {
    render(<UsageStatsDialog choose={vi.fn()} onClose={vi.fn()} reask={false} saving={false} />)

    const footer = screen.getByRole('dialog').querySelector<HTMLElement>('[data-slot="dialog-footer"]')!
    const labels = within(footer)
      .getAllByRole('button')
      .map(button => button.textContent?.trim())

    expect(labels).toEqual([copy.dialog.notNow, copy.dialog.share, copy.card.decline])
  })
})
