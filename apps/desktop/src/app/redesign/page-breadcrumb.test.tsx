import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { PageBreadcrumb } from './page-breadcrumb'
import { PageHeader } from './page-header'
import portalControlsCss from './portal-controls.css?inline'

afterEach(cleanup)

it('renders parent steps as links and the current page as plain text, separated by ›', () => {
  const openAgents = vi.fn()
  const openAgent = vi.fn()
  const { container } = render(
    <PageBreadcrumb
      items={[
        { label: 'Agents', onClick: openAgents },
        { label: 'Hermes', onClick: openAgent },
        { label: 'Providers' }
      ]}
      label="Agents"
    />
  )

  const breadcrumb = screen.getByRole('navigation', { name: 'Agents' })

  fireEvent.click(screen.getByRole('button', { name: 'Agents' }))
  fireEvent.click(screen.getByRole('button', { name: 'Hermes' }))
  expect(openAgents).toHaveBeenCalledOnce()
  expect(openAgent).toHaveBeenCalledOnce()

  const current = breadcrumb.querySelector('[aria-current="page"]')
  expect(current?.textContent).toBe('Providers')
  expect(current?.tagName).toBe('SPAN')
  expect(screen.queryByRole('button', { name: 'Providers' })).toBeNull()

  expect(container.querySelectorAll('nav')).toHaveLength(1)
})

it('marks only the terminal step as the current page', () => {
  render(
    <PageBreadcrumb
      items={[{ label: 'Settings' }, { label: 'Model', onClick: () => {} }, { label: 'Main model' }]}
      label="Settings"
    />
  )

  const current = screen.getAllByRole('navigation')[0].querySelectorAll('[aria-current="page"]')
  expect([...current].map(node => node.textContent)).toEqual(['Main model'])
})

it('lifts detail breadcrumbs out of the scroller into the caption band without unanchoring the page hero', () => {
  const root = window.document.documentElement
  const style = window.document.createElement('style')
  // jsdom's cssom does not evaluate width queries, so inject the desktop (min-width: 640px) block alone.
  const block = portalControlsCss.match(/@media\s*\(min-width:\s*640px\)\s*\{([\s\S]*?)\n\}/)?.[1] ?? ''
  expect(block).toContain('data-window-controls-end')
  // agent-settings.css's own rule: the scroller is the hero artwork's containing block.
  style.textContent = `.agent-page-scroll { position: relative }\n${block}`
  window.document.head.appendChild(style)
  root.setAttribute('data-shell', 'portal')
  root.setAttribute('data-window-controls-end', '')

  try {
    const { container } = render(
      <div data-overlay-surface="" data-page-surface="">
        <div className="agent-page-scroll">
          <PageHeader breadcrumb={<PageBreadcrumb items={[{ label: 'Hermes' }]} label="Agents" />} title="Hermes" />
        </div>
        <div className="routines-stage page-stage" data-scrolls="">
          <PageHeader breadcrumb={<PageBreadcrumb items={[{ label: 'Digest' }]} label="Routines" />} title="Digest" />
        </div>
      </div>
    )
    const position = (selector: string) =>
      [...container.querySelectorAll(selector)].map(node => window.getComputedStyle(node).position)
    const crumbs = () => position('.portal-page-breadcrumb').map(value => value === 'fixed')

    expect(crumbs()).toEqual([true, true])
    expect(position('.agent-page-scroll')).toEqual(['relative'])

    // Right to left, the trail starts under the caption buttons: it stays in the flow below them.
    root.setAttribute('dir', 'rtl')
    expect(crumbs()).toEqual([false, false])
    root.removeAttribute('dir')

    // macOS, and any window whose OS draws its own controls.
    root.removeAttribute('data-window-controls-end')
    expect(crumbs()).toEqual([false, false])

    root.setAttribute('data-window-controls-end', '')
    container.firstElementChild!.setAttribute('data-in-tile', '')
    expect(crumbs()).toEqual([false, false])
  } finally {
    style.remove()
    root.removeAttribute('data-shell')
    root.removeAttribute('data-window-controls-end')
    root.removeAttribute('dir')
  }
})
