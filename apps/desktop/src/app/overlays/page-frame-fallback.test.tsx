import { cleanup, render, screen } from '@testing-library/react'
import { Suspense } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { lazyView } from '@/lib/lazy-view'
import { $shellChoice } from '@/store/shell-variant'

import { PageFrameFallback, SettingsFrameFallback } from './page-frame-fallback'
import { WorkspacePageFallback } from './page-header-skeleton'

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

// A page whose chunk never arrives: the Suspense fallback is all there is to see.
const PendingPage = lazyView<object>(() => new Promise(() => undefined))

function renderPending(fallback: React.ReactNode, route = '/') {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <Suspense fallback={fallback}>
        <PendingPage />
      </Suspense>
    </MemoryRouter>
  )
}

describe('a routed page while its code loads', () => {
  it('shows the full-page frame and busy header without a 340px list panel (HADESK-265)', () => {
    renderPending(<PageFrameFallback frame="schedules" onClose={vi.fn()} />)

    expect(screen.queryByRole('complementary')).toBeNull()
    const header = screen.getByLabelText(en.common.loading)
    expect(header.getAttribute('aria-busy')).toBe('true')
    expect(header.querySelector('h1')).toBeTruthy()
  })

  it('frames the Settings route as an agent page with its breadcrumb when it names an agent', () => {
    const { container } = renderPending(<SettingsFrameFallback onClose={vi.fn()} />, '/settings?agentProfile=work')

    expect(screen.queryByRole('complementary')).toBeNull()
    expect(container.querySelector('.page-frame-breadcrumb')).toBeTruthy()
  })

  it('gives a workspace page its known title in the page column', () => {
    renderPending(<WorkspacePageFallback frame="library" />)

    expect(screen.getByRole('heading', { level: 1, name: en.simplifiedAgents.library })).toBeTruthy()
  })

  it('leaves classic with its blank wait', () => {
    $shellChoice.set(false)
    const { container } = renderPending(<PageFrameFallback frame="schedules" onClose={vi.fn()} />)

    expect(container.textContent).toBe('')
  })
})
