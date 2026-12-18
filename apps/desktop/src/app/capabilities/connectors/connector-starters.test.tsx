// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { curatedConnectorStarters, curatedSkillStarters } from '../catalog/curated-starters'

import { ConnectorStarters } from './connector-starters'
import type { ConnectorCardModel, ConnectorState } from './types'

const stage = vi.hoisted(() => vi.fn(async () => undefined))

vi.mock('../catalog/stage-starter', () => ({
  stageStarterDraft: stage,
  starterAgentFor: (scope: { connectionId?: string; profile?: string }) => ({
    connectionId: scope.connectionId ?? null,
    profile: scope.profile ?? 'default'
  })
}))

afterEach(() => {
  cleanup()
  stage.mockClear()
})

const card = (state: ConnectorState, slug = 'gmail') =>
  ({ name: 'Gmail', slug, state, residency: 'hosted' }) as unknown as ConnectorCardModel

const prompt = curatedConnectorStarters('gmail')[0]

it('shows a turned-off connector as blocked before anything is staged, and only drafts the ask', () => {
  const { container } = render(<ConnectorStarters card={card('off')} profile={{ profile: 'work' }} />)

  expect(container.querySelector('[data-catalog-starters]')?.getAttribute('data-catalog-starters')).toBe('blocked')
  expect(container.querySelector('[data-starter-readiness]')?.textContent).toContain(
    'Gmail is turned off, so the agent is blocked from using it.'
  )

  fireEvent.click(screen.getByText(prompt))

  // The page's own agent, the exact reviewed words, and nothing else: no connect, sign-in or toggle.
  // The new chat says the app is off beside the draft; the draft itself is the exact sentence.
  expect(stage).toHaveBeenCalledExactlyOnceWith({ connectionId: null, profile: 'work' }, prompt, { name: 'Gmail' })
})

it('a connected app stages its starter with no notice', () => {
  render(<ConnectorStarters card={card('connected')} profile={{}} />)
  fireEvent.click(screen.getByText(prompt))

  expect(stage).toHaveBeenCalledExactlyOnceWith({ connectionId: null, profile: 'default' }, prompt, undefined)
})

it.each([
  ['connected', 'ready'],
  ['available', 'needsConnect'],
  ['expired', 'needsConnect'],
  ['connecting', 'checking']
] as const)('a %s connector reads as %s', (state, readiness) => {
  const { container } = render(<ConnectorStarters card={card(state)} profile={undefined} />)

  expect(container.querySelector('[data-catalog-starters]')?.getAttribute('data-catalog-starters')).toBe(readiness)
})

it('uses only the bundled examples: unknown apps, inherited keys and community skills get none', () => {
  const { container } = render(<ConnectorStarters card={card('connected', 'some-new-app')} profile={undefined} />)

  expect(container.querySelector('[data-connector-starters]')).toBeNull()
  expect(curatedConnectorStarters('constructor')).toEqual([])
  expect(curatedSkillStarters({ name: 'github', source: 'community' })).toEqual([])
  expect(curatedSkillStarters({ name: 'github', source: 'official' }).length).toBeGreaterThan(0)
})
