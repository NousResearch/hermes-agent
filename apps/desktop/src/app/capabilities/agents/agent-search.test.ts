import { expect, it } from 'vitest'

import type { CatalogEntry } from '../catalog/catalog-data'
import { EMPTY_FACETS, filterCatalog } from '../catalog/catalog-query'

import { paper, rows } from './agent-fixtures'
import { searchAgents } from './agent-search'
import { parseAgentCatalog } from './catalog'

const cards = parseAgentCatalog([
  ...rows,
  { ...paper, name: 'refund-tracker', title: 'Refund Tracker' },
  { ...paper, name: 'recap', title: 'Meeting Recap', category: 'work' },
  { ...paper, name: 'competitors', title: 'Competitor Watch', category: 'research' },
  { ...paper, name: 'interview', title: 'Interview Coordinator', description: 'Reach candidates.' },
  { ...paper, name: 'priorities', title: 'Boundaries & Priorities', description: 'Learn how to set a boundary.' }
])

const names = (query: string, entries: CatalogEntry[] = cards) => searchAgents(entries, query).map(entry => entry.name)

it('ranks a category-backed title prefix above other prefixes, title words and metadata', () => {
  const results = names('Re')
  expect(results[0]).toBe('Research Desk')
  expect(results).not.toContain('Interview Coordinator')
  const labels = cards.filter(card => /\bre/i.test(`${card.name} ${card.categoryLabel} ${card.source} ${card.author}`))
  expect(new Set(results)).toEqual(new Set(labels.map(card => card.name)))
  expect(results.indexOf('Refund Tracker')).toBeLessThan(results.indexOf('Meeting Recap'))
  expect(results.indexOf('Meeting Recap')).toBeLessThan(results.indexOf('Competitor Watch'))
  expect(names('Research')).toEqual(['Research Desk', 'Research Methods Tutor', 'Competitor Watch'])
})

it('preserves ties and puts descriptions after metadata without matching starter prompts', () => {
  const learning = cards.filter(card => card.categoryLabel === 'Learning').reverse()
  const prose = cards.find(card => card.name === 'Boundaries & Priorities')!
  const ordered = [prose, ...learning]
  expect(searchAgents(ordered, '  ')).toBe(ordered)
  expect(searchAgents(ordered, 'learn')).toEqual([...learning, prose])
  expect(names('review')).not.toContain('Interview Coordinator')
})

it('combines author, source and title words without restoring filtered cards', () => {
  const community = filterCatalog(cards, { ...EMPTY_FACETS, sources: ['community'] }, '', () => false, 'agents')
  expect(searchAgents(community, '@LearnLab')).toEqual(community)
  expect(names('  @lear   meth-rese ', community)).toEqual(['Research Methods Tutor'])
  expect(names('learnlab community research')).toEqual(['Research Methods Tutor'])
  expect(names('@research')).toEqual([])
})

it('matches app names, connector IDs and short playbook titles in agent metadata', () => {
  const entries = parseAgentCatalog([
    {
      ...paper,
      connectors: [{ slug: 'google-mail', name: 'Gmail' }],
      plugins: [{ name: 'GitHub' }],
      mcpServers: [{ name: 'Linear' }],
      playbooks: [{ name: 'review-changes', title: 'PR review' }]
    },
    ...rows.slice(1)
  ])
  for (const term of ['gmail', 'google', 'github', 'linear', 'pr', 'changes']) {
    expect(names(term, entries)).toEqual([paper.title])
  }
})
