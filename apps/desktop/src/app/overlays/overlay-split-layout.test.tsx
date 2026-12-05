import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { Settings2 } from '@/lib/icons'
import { setSidebarOpen } from '@/store/layout'

import { organizationNavGroup } from '../settings/organization-nav'

import { OverlayNav, type OverlayNavGroup } from './overlay-split-layout'
import { PageToolbar } from './page-toolbar'

afterEach(() => {
  cleanup()
  act(() => setSidebarOpen(true))
})

it('only a titled nav is the page panel the band offers to show again once folded', () => {
  const groups: OverlayNavGroup[] = [
    { active: true, id: 'overview', label: 'Overview', icon: Settings2, onSelect: vi.fn() }
  ]

  act(() => setSidebarOpen(false))

  const { rerender } = render(
    <>
      <PageToolbar onBack={vi.fn()} />
      <OverlayNav groups={groups} />
    </>
  )

  // An untitled nav (Command Center) has no panel to fold, so a "Show sidebar" there would do nothing.
  expect(screen.queryByRole('button', { name: 'Show sidebar' })).toBeNull()

  rerender(
    <>
      <PageToolbar onBack={vi.fn()} />
      <OverlayNav groups={groups} title="Settings" />
    </>
  )
  expect(screen.getByRole('button', { name: 'Show sidebar' })).toBeTruthy()
})

it('expands independently of navigation and reveals a newly selected child', () => {
  const select = vi.fn()

  const group = (active: boolean, child: string): OverlayNavGroup => ({
    active,
    id: 'appearance',
    label: 'Appearance',
    icon: Settings2,
    onSelect: select,
    children: ['General', 'Theme'].map(label => ({
      active: active && child === label,
      id: label,
      label,
      icon: Settings2,
      onSelect: select
    }))
  })

  const { container, rerender } = render(<OverlayNav groups={[group(false, '')]} />)
  const rail = within(container.querySelector('[data-tour="overlay-nav"]') as HTMLElement)
  fireEvent.click(rail.getByRole('button', { name: 'Expand: Appearance' }))
  expect(select).not.toHaveBeenCalled()
  expect(rail.getByRole('button', { name: 'Theme' })).toBeTruthy()
  fireEvent.click(rail.getByRole('button', { name: 'Theme' }))
  expect(select).toHaveBeenCalledOnce()
  rerender(<OverlayNav groups={[group(true, 'Theme')]} />)
  fireEvent.click(rail.getByRole('button', { name: 'Collapse: Appearance' }))
  expect(select).toHaveBeenCalledOnce()
  expect(rail.queryByRole('button', { name: 'Theme' })).toBeNull()
  rerender(<OverlayNav groups={[group(true, 'General')]} />)
  expect(rail.getByRole('button', { name: 'General' }).getAttribute('aria-current')).toBe('page')
  expect(rail.getByRole('button', { name: 'Collapse: Appearance' }).getAttribute('aria-expanded')).toBe('true')
})

it('toggles a page-less group from its label without navigating', () => {
  const select = vi.fn()

  const group: OverlayNavGroup = {
    active: false,
    id: 'organization',
    label: 'Organization',
    icon: Settings2,
    onSelect: select,
    toggleOnSelect: true,
    children: [
      { active: false, id: 'general', label: 'General info', icon: Settings2, onSelect: select },
      { active: false, id: 'members', label: 'Members', icon: Settings2, onSelect: select }
    ]
  }

  const { container } = render(<OverlayNav groups={[group]} />)
  const rail = within(container.querySelector('[data-tour="overlay-nav"]') as HTMLElement)

  expect(rail.queryByRole('button', { name: 'Members' })).toBeNull()

  fireEvent.click(rail.getByRole('button', { name: 'Organization' }))
  expect(select).not.toHaveBeenCalled()
  expect(rail.getByRole('button', { name: 'Members' })).toBeTruthy()

  fireEvent.click(rail.getByRole('button', { name: 'Organization' }))
  expect(rail.queryByRole('button', { name: 'Members' })).toBeNull()
})

it('fills only the current page when a third-level sub-page is open; its parent is named, not filled', () => {
  const noop = vi.fn()

  const groups: OverlayNavGroup[] = [
    {
      active: true,
      id: 'plugins',
      label: 'Plugins',
      icon: Settings2,
      onSelect: noop,
      children: [
        {
          active: true,
          id: 'hello',
          label: 'Hello Runtime',
          icon: Settings2,
          onSelect: noop,
          children: [{ active: true, id: 'about', label: 'About', icon: Settings2, onSelect: noop }]
        }
      ]
    }
  ]

  const { container } = render(<OverlayNav groups={groups} />)
  const rail = within(container.querySelector('[data-tour="overlay-nav"]') as HTMLElement)
  const parent = rail.getByRole('button', { name: 'Hello Runtime' })
  const page = rail.getByRole('button', { name: 'About' })

  expect(page.getAttribute('aria-current')).toBe('page')
  expect(page.className).toContain('bg-(--chrome-action-hover)')
  expect(parent.getAttribute('aria-current')).toBeNull()
  expect(parent.className).toContain('bg-transparent')
  expect(parent.className).toContain('font-medium')
})

it('renders an optional identity header above the nav groups on the wide rail', () => {
  const groups: OverlayNavGroup[] = [
    {
      active: true,
      id: 'profile',
      label: 'Profile',
      icon: Settings2,
      onSelect: vi.fn()
    }
  ]

  const { container } = render(<OverlayNav groups={groups} header={<div>Identity</div>} />)
  const rail = within(container.querySelector('[data-tour="overlay-nav"]') as HTMLElement)
  const header = rail.getByText('Identity')
  const navItem = rail.getByRole('button', { name: 'Profile' })

  expect(header.compareDocumentPosition(navItem) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})

// A route tile's nav swap is a container query, which jsdom never applies: read the shipped rules
// from disk and hold them to the same contract the rendered rail and bar are tested against.
const PORTAL_LAYOUT = readFileSync(
  join(dirname(fileURLToPath(import.meta.url)), '../redesign/portal-layout.css'),
  'utf8'
).replace(/\/\*[\s\S]*?\*\//g, '')

/** The body of the first `prelude { … }` block, braces balanced. */
function blockBody(css: string, prelude: string): string {
  const start = css.indexOf(prelude)

  expect(start).toBeGreaterThanOrEqual(0)

  const open = css.indexOf('{', start)
  let depth = 0

  for (let index = open; index < css.length; index += 1) {
    if (css[index] === '{') {
      depth += 1
    } else if (css[index] === '}' && --depth === 0) {
      return css.slice(open + 1, index)
    }
  }

  throw new Error(`unclosed ${prelude}`)
}

interface CssRule {
  selector: string
  declarations: string[]
}

/** Every innermost rule's selector and declarations, quotes normalised. */
function rulesIn(css: string): CssRule[] {
  return [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map(([, selector, declarations]) => ({
    selector: selector.replace(/\s+/g, ' ').replace(/'/g, '"').trim(),
    declarations: declarations
      .split(';')
      .map(declaration => declaration.replace(/\s+/g, ' ').trim())
      .filter(Boolean)
  }))
}

/** Declared values for one property across every rule whose selector names `selector`. */
function valuesIn(rules: CssRule[], selector: string, property: string): string[] {
  const needle = selector.replace(/'/g, '"')

  return rules
    .filter(rule => rule.selector.includes(needle))
    .flatMap(rule => rule.declarations)
    .filter(declaration => declaration.startsWith(`${property}:`))
    .map(declaration => declaration.slice(property.length + 1).trim())
}

it('offers every section from the narrow dropdown bar, not just the rail', async () => {
  const select = vi.fn()
  const groups: OverlayNavGroup[] = [
    { active: true, id: 'general', label: 'General', icon: Settings2, onSelect: select },
    {
      active: false,
      gapBefore: true,
      id: 'appearance',
      label: 'Appearance',
      icon: Settings2,
      onSelect: select,
      children: [{ active: false, id: 'theme', label: 'Theme', icon: Settings2, onSelect: select }]
    }
  ]

  const { container } = render(<OverlayNav groups={groups} title="Settings" />)
  const bar = container.querySelector('[data-slot="overlay-nav-bar"]') as HTMLElement

  expect(bar).toBeTruthy()
  expect(bar.textContent).toContain('General')

  fireEvent.pointerDown(within(bar).getByRole('button'), { button: 0, ctrlKey: false })
  const items = await screen.findAllByRole('menuitem')

  // The narrow fallback lists every group and its children, as the rail does.
  expect(items.map(item => item.textContent)).toEqual(['General', 'Appearance', 'Theme'])

  fireEvent.click(screen.getByRole('menuitem', { name: 'Theme' }))
  expect(select).toHaveBeenCalledOnce()
})

it('toggles a page-less organization group in the narrow menu without navigating', async () => {
  const openOrganization = vi.fn()
  const groups: OverlayNavGroup[] = [
    { active: true, id: 'general', label: 'General', icon: Settings2, onSelect: vi.fn() },
    organizationNavGroup({
      copy: { general: 'General info', members: 'Members', organization: 'Organization' },
      openOrganizationProfile: openOrganization
    })
  ]

  const { container } = render(<OverlayNav groups={groups} title="Settings" />)
  const bar = container.querySelector('[data-slot="overlay-nav-bar"]') as HTMLElement
  fireEvent.pointerDown(within(bar).getByRole('button'), { button: 0, ctrlKey: false })
  const organization = await screen.findByRole('menuitem', { name: 'Organization' })

  expect(screen.queryByRole('menuitem', { name: 'Members' })).toBeNull()
  fireEvent.click(organization)
  expect(openOrganization).not.toHaveBeenCalled()
  expect(screen.getByRole('menuitem', { name: 'Organization' }).getAttribute('aria-expanded')).toBe('true')
  fireEvent.click(screen.getByRole('menuitem', { name: 'Members' }))
  expect(openOrganization).toHaveBeenCalledExactlyOnceWith('/organization-members')
})

it('swaps the rail and the bar at one viewport breakpoint, never leaving both on the same width', () => {
  const groups: OverlayNavGroup[] = [
    { active: true, id: 'general', label: 'General', icon: Settings2, onSelect: vi.fn() }
  ]

  const { container } = render(<OverlayNav groups={groups} />)
  const rail = container.querySelector('[data-tour="overlay-nav"]') as HTMLElement
  const bar = container.querySelector('[data-slot="overlay-nav-bar"]') as HTMLElement

  // A wide window shows the rail only; the bar is the narrow fallback.
  expect(rail.className.split(' ')).not.toContain('hidden')
  expect(bar.className.split(' ')).toContain('hidden')
  expect(rail.className.match(/max-\[([\d.]+rem)\]/g)).toEqual(['max-[47.5rem]'])
  expect(bar.className.match(/max-\[([\d.]+rem)\]/g)).toEqual(['max-[47.5rem]'])
})

it('makes the same swap from the tile’s own width, inside the tile’s container query', () => {
  const tileContainer = rulesIn(PORTAL_LAYOUT).find(
    rule => rule.selector.includes('[data-route-tile]') && rule.declarations.includes('container-type: inline-size')
  )

  expect(tileContainer).toBeTruthy()

  const tileBlock = blockBody(PORTAL_LAYOUT, '@container (max-width: 48rem)')
  const tileRules = rulesIn(tileBlock)

  // Scoped to the tile, so a wide window's page keeps its column.
  for (const rule of tileRules) {
    expect(rule.selector).toContain('[data-route-tile]')
  }

  // The rail hides and its dropdown bar shows in the same block, at the same width.
  expect(valuesIn(tileRules, "[data-tour='overlay-nav']", 'display')).toEqual(['none'])
  expect(valuesIn(tileRules, "[data-slot='overlay-nav-bar']", 'display')).toEqual(['flex'])
  // A pane has no titlebar band to inherit, so the bar row sizes to its own trigger.
  expect(valuesIn(tileRules, "[data-slot='overlay-nav-bar']", 'height')).toEqual(['auto'])

  // The single-column split and the main row the bar needs are laid down with it.
  expect(valuesIn(tileRules, "[data-slot='overlay-split']", 'grid-template-columns')).toEqual(['minmax(0, 1fr)'])
  expect(valuesIn(tileRules, "[data-slot='overlay-split']", 'grid-template-rows')).toEqual(['auto minmax(0, 1fr)'])
  expect(valuesIn(tileRules, "[data-slot='overlay-main']", 'grid-column')).toEqual(['1 / -1'])
  expect(valuesIn(tileRules, "[data-slot='overlay-main']", 'grid-row')).toEqual(['2'])
})

it('never folds a list→detail page’s panel in a tile: it is the page’s only navigation', () => {
  // Agents, Routines and Library list their sections in .page-sidebar-panel and have no dropdown,
  // so hiding it with the rail would leave a narrow tile with nothing in its place.
  const tileBlock = blockBody(PORTAL_LAYOUT, '@container (max-width: 48rem)')

  expect(valuesIn(rulesIn(tileBlock), '.page-sidebar-panel', 'display')).not.toContain('none')
  expect(tileBlock).not.toMatch(/\.page-sidebar-panel[^{}]*\{[^{}]*display:\s*none/)

  const routeTileRules = rulesIn(PORTAL_LAYOUT).filter(
    rule => rule.selector.includes('[data-route-tile]') && rule.selector.includes('.page-sidebar-panel')
  )

  expect(routeTileRules.flatMap(rule => rule.declarations)).not.toContain('display: none')
})
