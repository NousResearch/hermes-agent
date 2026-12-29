// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { ConnectorsDirectory } from './connectors-directory'
import { EMPTY_CONNECTORS_FILTER } from './derive'
import type { ConnectorCardModel, ConnectorsFilter } from './types'

function hosted(slug: string, name: string, state: 'available' | 'connected' | 'off' = 'available'): ConnectorCardModel {
  const connected = state === 'connected'

  return {
    inCatalog: true,
    name,
    residency: 'hosted',
    slug,
    state,
    stateWord: state === 'off' ? 'offForYou' : state,
    ways: { hosted: { accounts: [], connected, retiredAccounts: [], state }, local: null }
  }
}

const CARDS = [
  hosted('notion', 'Notion', 'connected'),
  hosted('quickbooks', 'QuickBooks'),
  hosted('gmail', 'Gmail'),
  hosted('instagram', 'Instagram'),
  hosted('stripe_mcp', 'Stripe')
]

function Page({ cards = CARDS }: { cards?: ConnectorCardModel[] }) {
  const [filter, setFilter] = useState<ConnectorsFilter>(EMPTY_CONNECTORS_FILTER)

  return (
    <I18nProvider>
      <ConnectorsDirectory cards={cards} filter={filter} onFilterChange={setFilter} onOpen={() => {}} />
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
    expect(sectionIds(container)).toEqual(['yours', 'google', 'business', 'social', 'money'])
  })

  it('heads turned-off apps with their own title, not Connected', () => {
    const { container } = render(<Page cards={[...CARDS, hosted('linear', 'Linear', 'off')]} />)
    const heads = Array.from(container.querySelectorAll('[data-connectors-section]')).map(node => [
      node.getAttribute('data-connectors-section'),
      within(node as HTMLElement).getByRole('heading', { level: 2 }).textContent
    ])

    expect(heads.at(0)).toEqual(['yours', 'Connected1'])
    expect(heads.at(-1)).toEqual(['off', 'Turned off1'])
  })

  it('keeps a picked category on the bar, and removable, when a new search leaves it empty', () => {
    const { container } = render(<Page />)
    const bar = container.querySelector('[data-connectors-filters]') as HTMLElement

    fireEvent.click(within(bar).getByRole('button', { name: /^Business/ }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'insta' } })

    const chip = within(bar).getByRole('button', { name: /^Business/ })

    expect(sectionIds(container)).toEqual([])
    expect(chip.getAttribute('aria-pressed')).toBe('true')

    fireEvent.click(chip)

    expect(sectionIds(container)).toEqual(['social'])
    expect(within(bar).queryByRole('button', { name: /^Business/ })).toBeNull()
  })

  it('narrows the page to one category when its chip is clicked, and back with All', () => {
    const { container } = render(<Page />)
    const bar = container.querySelector('[data-connectors-filters]') as HTMLElement

    fireEvent.click(within(bar).getByRole('button', { name: /^Business/ }))

    expect(sectionIds(container)).toEqual(['business'])
    expect(screen.getByText('QuickBooks')).toBeTruthy()
    expect(screen.queryByText('Instagram')).toBeNull()

    fireEvent.click(within(bar).getByRole('button', { name: 'All' }))

    expect(sectionIds(container)).toEqual(['yours', 'google', 'business', 'social', 'money'])
  })
})
