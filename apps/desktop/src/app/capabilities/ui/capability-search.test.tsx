// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { CapabilitySearch } from './capability-search'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function stubViewport(matches: boolean) {
  vi.stubGlobal(
    'matchMedia',
    vi.fn(() => ({ matches, addEventListener: vi.fn(), removeEventListener: vi.fn() }))
  )
}

describe('CapabilitySearch mobile collapse', () => {
  it('collapses the scope badge and actions into a kebab when menu rows are supplied', async () => {
    stubViewport(true)

    render(
      <CapabilitySearch
        actions={<button type="button">Inline action</button>}
        menuActions={<button type="button">Menu action</button>}
        menuLabel="More actions"
        onChange={() => undefined}
        placeholder="Search plugins"
        scope="Plugins"
        value=""
      />
    )

    // The scope badge and the inline cluster are gone on the narrow header.
    expect(screen.queryByText('Plugins')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Inline action' })).toBeNull()

    fireEvent.pointerDown(screen.getByRole('button', { name: 'More actions' }), {
      button: 0,
      pointerType: 'mouse'
    })

    expect(await screen.findByRole('button', { name: 'Menu action' })).toBeTruthy()
  })

  it('keeps the badge and inline actions on desktop', () => {
    stubViewport(false)

    render(
      <CapabilitySearch
        actions={<button type="button">Inline action</button>}
        menuActions={<button type="button">Menu action</button>}
        menuLabel="More actions"
        onChange={() => undefined}
        placeholder="Search plugins"
        scope="Plugins"
        value=""
      />
    )

    expect(screen.getByText('Plugins')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Inline action' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'More actions' })).toBeNull()
  })

  it('hides the scope badge on mobile even without menu rows, keeping inline actions', () => {
    stubViewport(true)

    render(
      <CapabilitySearch
        actions={<button type="button">Inline action</button>}
        onChange={() => undefined}
        placeholder="Search skills"
        scope="Skills"
        value=""
      />
    )

    // Every capability tab drops the label on a narrow header…
    expect(screen.queryByText('Skills')).toBeNull()
    // …but only a page with a menu collapses its actions; the rest stay inline.
    expect(screen.getByRole('button', { name: 'Inline action' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Skills' })).toBeNull()
  })
})
