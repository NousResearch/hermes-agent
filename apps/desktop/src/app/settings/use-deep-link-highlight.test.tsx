// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { type ReactElement, useEffect, useState } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useDeepLinkHighlight } from './use-deep-link-highlight'

const TARGET = 'setting-field-deep.target'

function LocationProbe() {
  const { search } = useLocation()

  return <output data-testid="location">{search}</output>
}

function Harness({ delay = 0, nested = false }: { delay?: number; nested?: boolean }) {
  const [mounted, setMounted] = useState(delay === 0)

  useDeepLinkHighlight({ elementId: key => `setting-field-${key}`, param: 'field', ready: () => true })

  useEffect(() => {
    if (delay === 0) {
      return
    }

    const timer = window.setTimeout(() => setMounted(true), delay)

    return () => window.clearTimeout(timer)
  }, [delay])

  const target = mounted ? <div id={TARGET}>target</div> : null

  return (
    <details>
      <summary>Outer</summary>
      {nested ? (
        <details>
          <summary>Inner</summary>
          {target}
        </details>
      ) : (
        target
      )}
    </details>
  )
}

function ControlledHarness() {
  const [open, setOpen] = useState(false)
  const [, setTick] = useState(0)

  useDeepLinkHighlight({ elementId: key => `setting-field-${key}`, param: 'field', ready: () => true })

  return (
    <>
      <button onClick={() => setTick(tick => tick + 1)} type="button">
        rerender
      </button>
      <details onToggle={event => setOpen(event.currentTarget.open)} open={open}>
        <summary data-open={String(open)}>Advanced</summary>
        <div id={TARGET}>target</div>
      </details>
    </>
  )
}

function renderRoute(ui: ReactElement) {
  return render(
    <MemoryRouter initialEntries={['/settings?field=deep.target']}>
      {ui}
      <LocationProbe />
    </MemoryRouter>
  )
}

beforeEach(() => {
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('useDeepLinkHighlight', () => {
  it.each([
    [true, 'auto'],
    [false, 'smooth'],
    [undefined, 'smooth']
  ] as const)('scrolls and focuses with reduced motion set to %s', async (reduced, behavior) => {
    vi.stubGlobal(
      'matchMedia',
      reduced === undefined
        ? undefined
        : (query: string) => ({ matches: reduced && query === '(prefers-reduced-motion: reduce)' })
    )
    const { container } = renderRoute(<Harness />)

    await waitFor(() => expect(Element.prototype.scrollIntoView).toHaveBeenCalledWith({ behavior, block: 'center' }))
    expect(container.ownerDocument.activeElement?.id).toBe(TARGET)
  })

  it('reveals a deep-link target that mounts after the first attempt', async () => {
    const { container } = renderRoute(<Harness delay={240} />)

    expect(container.querySelector('details')?.open).toBe(false)
    expect(screen.getByTestId('location').textContent).toContain('field=')

    await waitFor(() =>
      expect(container.ownerDocument.getElementById(TARGET)?.classList.contains('setting-field-highlight')).toBe(true)
    )

    expect(container.querySelector('details')?.open).toBe(true)
    expect(container.ownerDocument.activeElement?.id).toBe(TARGET)
    // The link is consumed only after the row was actually found and flashed.
    // The router commits that navigation inside startTransition, so the location
    // catches up a render after the highlight lands: wait for it, not the clock.
    await waitFor(() => expect(screen.getByTestId('location').textContent).not.toContain('field='))
  })

  it('opens every enclosing disclosure, including nested ones', async () => {
    const { container } = renderRoute(<Harness nested />)

    await waitFor(() => {
      const disclosures = [...container.querySelectorAll('details')]

      expect(disclosures).toHaveLength(2)
      expect(disclosures.every(details => details.open)).toBe(true)
    })
  })

  it('syncs the toggle back to a disclosure whose owner controls its open state', async () => {
    const { container } = renderRoute(<ControlledHarness />)

    await waitFor(() =>
      expect(container.ownerDocument.getElementById(TARGET)?.classList.contains('setting-field-highlight')).toBe(true)
    )

    const details = container.querySelector('details')!

    expect(details.open).toBe(true)
    expect(details.querySelector('summary')?.getAttribute('data-open')).toBe('true')
    // A later parent render re-applies the controlled prop; it must still be open.
    fireEvent.click(screen.getByRole('button', { name: 'rerender' }))
    expect(details.open).toBe(true)
  })
})
