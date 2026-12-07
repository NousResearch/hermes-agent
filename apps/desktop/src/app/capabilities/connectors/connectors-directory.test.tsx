// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { ConnectorsDirectory } from './connectors-directory'
import { EMPTY_CONNECTORS_FILTER } from './derive'
import type { ConnectorCardModel, ConnectorsFilter } from './types'

function hosted(slug: string, name: string, connected = false): ConnectorCardModel {
  const state = connected ? 'connected' : 'available'

  return {
    inCatalog: true,
    name,
    residency: 'hosted',
    slug,
    state,
    stateWord: state,
    ways: { hosted: { accounts: [], connected, retiredAccounts: [], state }, local: null }
  }
}

const CARDS = [
  hosted('notion', 'Notion', true),
  hosted('quickbooks', 'QuickBooks'),
  hosted('gmail', 'Gmail'),
  hosted('instagram', 'Instagram'),
  hosted('stripe_mcp', 'Stripe')
]

function Page() {
  const [filter, setFilter] = useState<ConnectorsFilter>(EMPTY_CONNECTORS_FILTER)

  return (
    <I18nProvider>
      <ConnectorsDirectory cards={CARDS} filter={filter} onFilterChange={setFilter} onOpen={() => {}} />
    </I18nProvider>
  )
}

const sectionIds = (container: HTMLElement) =>
  Array.from(container.querySelectorAll('[data-connectors-section]')).map(node => node.getAttribute('data-connectors-section'))

afterEach(cleanup)

describe('classic Connectors page', () => {
  it('shows category chips and lists apps by category under your connected ones', () => {
    const { container } = render(<Page />)
    const bar = container.querySelector('[data-connectors-filters]') as HTMLElement

    expect(within(bar).getByRole('button', { name: /^Business/ })).toBeTruthy()
    expect(within(bar).getByRole('button', { name: /^Social media/ })).toBeTruthy()
    expect(sectionIds(container)).toEqual(['yours', 'business', 'social', 'money'])
  })

  it('narrows the page to one category when its chip is clicked, and back with All', () => {
    const { container } = render(<Page />)
    const bar = container.querySelector('[data-connectors-filters]') as HTMLElement

    fireEvent.click(within(bar).getByRole('button', { name: /^Business/ }))

    expect(sectionIds(container)).toEqual(['business'])
    expect(screen.getByText('QuickBooks')).toBeTruthy()
    expect(screen.queryByText('Instagram')).toBeNull()

    fireEvent.click(within(bar).getByRole('button', { name: 'All' }))

    expect(sectionIds(container)).toEqual(['yours', 'business', 'social', 'money'])
  })
})
