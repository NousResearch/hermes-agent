import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { PageBreadcrumb } from './page-breadcrumb'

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

  const separators = [...breadcrumb.querySelectorAll('.portal-page-breadcrumb-sep')].map(node => node.textContent)
  expect(separators).toEqual(['›', '›'])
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
