import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import type { CatalogEntry } from './catalog-data'
import { CatalogListRow } from './catalog-list-row'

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

const renderRow = (author: string) =>
  render(
    <CatalogListRow
      entry={{ ...entry, author }}
      installed={false}
      kind="plugins"
      onCategory={() => {}}
      onOpen={() => {}}
      onSearch={() => {}}
      onTag={() => {}}
      selected={false}
    />
  )

// The list view shares the card's author line: no author, or one that only repeats the badge, names the source once.
it.each(['', 'community'])('a list row with author %j names its source once, on the badge', author => {
  renderRow(author)

  expect(screen.getAllByText(/^community$/i)).toHaveLength(1)
})

it('a list row whose author is a real publisher keeps the author beside the source badge', () => {
  renderRow('Jane Doe')

  expect(screen.getAllByText('Jane Doe')).toHaveLength(1)
  expect(screen.getAllByText('Community')).toHaveLength(1)
})
