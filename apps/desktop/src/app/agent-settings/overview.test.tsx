import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as BotsI18n from '@/plugins/hermes-bots/i18n'

import { AgentScreenRow } from './overview'

const state = vi.hoisted(() => ({ tone: 'live' as 'live' | 'missing' }))

vi.mock('@/app/chat/sidebar/portal/portal-agent-screen', () => ({
  AgentScreenThumbnail: () => <div className="portal-agent-screen-thumbnail" data-testid="screen-thumbnail" />,
  useAgentScreen: () => ({
    bot: {},
    open: vi.fn(async () => true),
    says: state.tone === 'missing' ? 'Not installed on this host' : undefined,
    tone: state.tone
  })
}))

vi.mock('@/plugins/hermes-bots/i18n', async importOriginal => ({
  ...(await importOriginal<typeof BotsI18n>()),
  useBots: () => ({
    bot: { openReasonTimeout: () => 'Timed out' },
    screen: { heroStart: 'Start', portalTitle: 'Screen' }
  })
}))

vi.mock('@/plugins/hermes-bots/screen-open', () => ({ startBotScreen: vi.fn() }))

const CSS = readFileSync(resolve(process.cwd(), 'src/app/agent-settings/agent-settings.css'), 'utf8')
const owner = { connectionId: 'local', profile: 'ops' }

afterEach(cleanup)

describe('agent overview Screen section', () => {
  it('gives the live preview its own Screen section rather than a stray tile', () => {
    state.tone = 'live'
    const { container } = render(<AgentScreenRow onOpened={vi.fn()} owner={owner} />)

    expect(screen.getByRole('heading', { level: 2, name: 'Screen' })).toBeTruthy()
    expect(
      container.querySelector('section.agent-overview-section .agent-overview-screen .portal-agent-screen-thumbnail')
    ).toBeTruthy()
  })

  it('centres the thumbnail inside the Screen section', () => {
    expect(CSS).toMatch(
      /\.agent-overview-screen \.portal-agent-screen-thumbnail\s*\{\s*margin-inline:\s*auto;?\s*\}/
    )
  })

  it('heads the Screen row when the screen cannot run', () => {
    state.tone = 'missing'
    render(<AgentScreenRow onOpened={vi.fn()} owner={owner} />)

    expect(screen.getByRole('heading', { level: 2, name: 'Screen' })).toBeTruthy()
    expect(screen.getByText('Not installed on this host')).toBeTruthy()
  })
})
