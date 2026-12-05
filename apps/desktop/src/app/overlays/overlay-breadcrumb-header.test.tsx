import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { Wrench } from '@/lib/icons'
import { $shellChoice } from '@/store/shell-variant'

import { OverlayBreadcrumbHeader } from './overlay-breadcrumb-header'

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

it('shares the V2 destination title while retaining breadcrumb and toolbar actions in classic', () => {
  $shellChoice.set(true)
  const openGroup = vi.fn()
  const openChild = vi.fn()
  const refresh = vi.fn()
  const group = { id: 'plugins', label: 'Plugins', active: true, icon: Wrench, onSelect: openGroup }
  const child = { ...group, id: 'kanban', label: 'Kanban', onSelect: openChild }
  const grandchild = { ...child, id: 'board', label: 'Board' }
  const { container } = render(
    <OverlayBreadcrumbHeader
      child={child}
      grandchild={grandchild}
      group={group}
      rootLabel="Settings"
      trailing={<button onClick={refresh}>Refresh</button>}
    />
  )
  expect(screen.getByRole('heading', { level: 1, name: 'Board' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))

  act(() => $shellChoice.set(false))
  expect(screen.queryByRole('heading')).toBeNull()
  expect(container.querySelector('[aria-current="page"]')?.textContent).toBe('Board')
  // The classic row rides under the overlay's titlebar drag band and never
  // scrolls, so every link and trailing control carves the band out.
  let carved: Element | null = screen.getByRole('button', { name: 'Refresh' })
  while (carved && !carved.className.includes('[-webkit-app-region:no-drag]')) {
    carved = carved.parentElement
  }
  expect(carved).not.toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Plugins' }))
  fireEvent.click(screen.getByRole('button', { name: 'Kanban' }))
  expect(openGroup).toHaveBeenCalledOnce()
  expect(openChild).toHaveBeenCalledOnce()
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
  expect(refresh).toHaveBeenCalledTimes(2)
})

it('shows Settings › Section › Page with the current page as plain text in the portal', () => {
  $shellChoice.set(true)
  const openGroup = vi.fn()
  const openChild = vi.fn()
  const group = { id: 'model', label: 'Model', active: true, icon: Wrench, onSelect: openGroup }
  const child = { ...group, id: 'main', label: 'Main model', onSelect: openChild }

  render(
    <OverlayBreadcrumbHeader
      child={child}
      group={group}
      onRootClick={vi.fn()}
      rootLabel="Settings"
    />
  )

  const breadcrumb = screen.getByRole('navigation', { name: 'Settings' })
  expect(screen.getByRole('heading', { level: 1, name: 'Main model' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Settings' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Model' }))
  expect(openGroup).toHaveBeenCalledOnce()

  const current = breadcrumb.querySelector('[aria-current="page"]')
  expect(current?.textContent).toBe('Main model')
  expect(current?.tagName).toBe('SPAN')
  expect([...breadcrumb.querySelectorAll('.portal-page-breadcrumb-sep')].map(node => node.textContent)).toEqual([
    '›',
    '›'
  ])
})

it('draws no trail on a top-level Settings section opened from the menu', () => {
  $shellChoice.set(true)
  const group = { id: 'providers', label: 'Providers', active: true, icon: Wrench, onSelect: vi.fn() }

  render(<OverlayBreadcrumbHeader group={group} rootLabel="Settings" />)

  expect(screen.getByRole('heading', { level: 1, name: 'Providers' })).toBeTruthy()
  expect(screen.queryByRole('navigation')).toBeNull()
})

it('renders a non-navigable middle crumb as plain text in both Portal and Classic', () => {
  $shellChoice.set(true)
  const openGroup = vi.fn()
  const openRoot = vi.fn()
  const group = { id: 'config:model', label: 'Model', active: true, icon: Wrench, onSelect: openGroup }
  const child = { ...group, id: 'config:model:main', label: 'Main model', onSelect: vi.fn() }

  const { container } = render(
    <OverlayBreadcrumbHeader
      child={child}
      group={group}
      groupNavigable={false}
      onRootClick={openRoot}
      rootLabel="Settings"
    />
  )

  const portalNav = screen.getByRole('navigation', { name: 'Settings' })
  expect(screen.getByRole('button', { name: 'Settings' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Model' })).toBeNull()
  const portalMiddle = screen.getByText('Model')
  expect(portalMiddle.tagName).toBe('SPAN')
  expect(portalMiddle.getAttribute('aria-current')).toBeNull()
  expect(portalNav.querySelector('[aria-current="page"]')?.textContent).toBe('Main model')

  act(() => $shellChoice.set(false))
  expect(screen.queryByRole('button', { name: 'Model' })).toBeNull()
  expect(screen.getByText('Model').tagName).toBe('SPAN')
  expect(container.querySelector('[aria-current="page"]')?.textContent).toBe('Main model')
  expect(openGroup).not.toHaveBeenCalled()
})
