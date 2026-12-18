import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { CatalogCard } from './catalog-card'
import type { CatalogEntry } from './catalog-data'

const entry = {
  id: 'plugins:demo',
  name: 'demo',
  description: 'A demo plugin',
  overview: '',
  category: '',
  categoryLabel: '',
  source: 'community',
  author: '',
  identifier: 'demo',
  repo: '',
  sha: '',
  subdir: '',
  version: '',
  requiresHermes: '',
  tags: [],
  platforms: [],
  requirements: [],
  tools: [],
  hooks: [],
  sourceUrl: null,
  docsUrl: null,
  imageUrl: null
} as unknown as CatalogEntry

afterEach(cleanup)

// No author, or one that only repeats the badge in another case: the source is named once either way.
it.each([
  ['default', ''],
  ['compact', ''],
  ['default', 'community'],
  ['compact', 'Community']
] as const)('a %s card with author %j names its source once, on the badge', (variant, author) => {
  render(
    <CatalogCard
      accentIndex={0}
      action={null}
      entry={{ ...entry, author }}
      onCategory={() => {}}
      onOpen={() => {}}
      onSearch={() => {}}
      onTag={() => {}}
      variant={variant}
    />
  )

  expect(screen.getAllByText(/^community$/i)).toHaveLength(1)
})

it('a card whose author is a real publisher keeps the author line beside the source badge', () => {
  render(
    <CatalogCard
      accentIndex={0}
      action={null}
      entry={{ ...entry, author: 'Jane Doe' }}
      onCategory={() => {}}
      onOpen={() => {}}
      onSearch={() => {}}
      onTag={() => {}}
    />
  )

  expect(screen.getAllByText('Jane Doe')).toHaveLength(1)
  expect(screen.getAllByText('Community')).toHaveLength(1)
})

// UX-048: an installed-state pill never shares the header row with the title and the switch, where
// it squeezed the plugin's name to an ellipsis; it gets its own line under the title.
it('draws the status pill under the title, outside the title/switch row', () => {
  render(
    <CatalogCard
      accentIndex={0}
      action={<button type="button">switch</button>}
      entry={entry}
      onCategory={() => {}}
      onOpen={() => {}}
      onSearch={() => {}}
      onTag={() => {}}
      status={<button type="button">Unused for 30 days</button>}
    />
  )

  const title = screen.getByRole('button', { name: 'demo' })
  const pill = screen.getByRole('button', { name: 'Unused for 30 days' })
  const headerRow = title.parentElement!

  expect(headerRow.contains(screen.getByRole('button', { name: 'switch' }))).toBe(true)
  expect(headerRow.contains(pill)).toBe(false)
  expect(pill.closest('[data-slot=catalog-card-status]')).not.toBeNull()
  // Reading order: title, then the pill below it.
  expect(title.compareDocumentPosition(pill) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})
