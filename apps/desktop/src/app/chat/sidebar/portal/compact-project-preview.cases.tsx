import { fireEvent, screen, within } from '@testing-library/react'
import { expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $portalAgentProjects, $portalProjectExpanded } from '@/store/portal-projects'
import { $sessions } from '@/store/session'
import { publishSessionState } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

/** The compact project preview contract, shared with the Portal sidebar suite: the caller owns
 *  the harness (mount, search, store resets in its beforeEach), these cases own the fixture. */
export function compactProjectPreviewCases(mount: () => void, searchFor: (value: string) => void) {
  // Two local projects of the default agent, five chats each, both folders open: the compact
  // preview fixture every project-fold test below starts from.
  function seedProjectPreviewFixture() {
    const owner = { connectionId: null, profile: 'default' }
    const sessionProject: Record<string, string> = {}
    const rows = []

    for (const project of ['alpha', 'beta']) {
      for (let index = 1; index <= 5; index += 1) {
        const id = `${project}-chat-${index}`
        sessionProject[id] = project
        rows.push(
          makeSessionInfo({
            id,
            last_active: (project === 'alpha' ? 500 : 400) - index * 10,
            profile: 'default',
            title: `${project === 'alpha' ? 'Alpha' : 'Beta'} chat ${index}`
          })
        )
      }
    }

    rows.push(makeSessionInfo({ id: 'research-chat', last_active: 1, profile: 'research', title: 'Research chat' }))
    $portalAgentProjects.set({
      [agentSidebarKey(owner)]: {
        projects: [
          { createdAt: 1, id: 'alpha', name: 'Alpha' },
          { createdAt: 2, id: 'beta', name: 'Beta' }
        ],
        sessionProject
      }
    })
    $portalProjectExpanded.set({ alpha: true, beta: true })
    $sessions.set(rows)
  }

  function projectGroup(name: string): HTMLElement {
    const group = screen.getByText(name, { selector: '.portal-project-name' }).closest('[data-slot="portal-project-group"]')

    if (!group) {
      throw new Error('project group not found')
    }

    return group as HTMLElement
  }

  it('folds every open project at three chats, revealing and folding each one independently', () => {
    seedProjectPreviewFixture()
    mount()

    const alpha = projectGroup('Alpha')
    const beta = projectGroup('Beta')

    expect(within(alpha).getByText('Alpha chat 3')).toBeTruthy()
    expect(within(alpha).queryByText('Alpha chat 4')).toBeNull()
    expect(within(beta).getByText('Beta chat 3')).toBeTruthy()
    expect(within(beta).queryByText('Beta chat 4')).toBeNull()

    fireEvent.click(within(alpha).getByRole('button', { name: /Show more/ }))

    expect(within(alpha).getByText('Alpha chat 4')).toBeTruthy()
    expect(within(alpha).getByText('Alpha chat 5')).toBeTruthy()
    // The sibling project's preview is untouched.
    expect(within(beta).queryByText('Beta chat 4')).toBeNull()
    expect(within(beta).getByRole('button', { name: /Show more/ })).toBeTruthy()

    fireEvent.click(within(alpha).getByRole('button', { name: /Show less/ }))

    expect(within(alpha).queryByText('Alpha chat 4')).toBeNull()
    expect(within(alpha).getByRole('button', { name: /Show more/ })).toBeTruthy()
  })

  it('counts the folded chats in the preview Show more', () => {
    seedProjectPreviewFixture()
    mount()

    expect(within(projectGroup('Alpha')).getByRole('button', { name: 'Show more (2)' })).toBeTruthy()
  })

  it('keeps a working chat visible past the project fold', () => {
    seedProjectPreviewFixture()
    publishSessionState('rt-alpha-5', { ...createClientSessionState('alpha-chat-5'), busy: true })
    mount()

    const alpha = projectGroup('Alpha')

    expect(within(alpha).getByText('Alpha chat 5')).toBeTruthy()
    expect(within(alpha).queryByText('Alpha chat 4')).toBeNull()
  })

  it('finds a folded project chat by search', () => {
    seedProjectPreviewFixture()
    mount()

    expect(screen.queryByText('Alpha chat 5')).toBeNull()

    searchFor('Alpha chat 5')

    expect(screen.getByText('Alpha chat 5')).toBeTruthy()
  })

  it('narrows the roster to one agent from the scope chooser and restores all agents', () => {
    seedProjectPreviewFixture()
    mount()

    expect(screen.getByText('Research chat')).toBeTruthy()

    const chooser = screen.getByRole('combobox', { name: 'Agents' })
    expect(within(chooser).getByRole('option', { name: 'All agents' })).toBeTruthy()

    fireEvent.change(chooser, { target: { value: agentSidebarKey({ connectionId: null, profile: 'default' }) } })

    expect(screen.queryByText('Research chat')).toBeNull()
    expect(screen.getByText('Alpha chat 3')).toBeTruthy()

    fireEvent.change(chooser, { target: { value: '' } })

    expect(screen.getByText('Research chat')).toBeTruthy()
    expect(screen.getByText('Alpha chat 3')).toBeTruthy()
  })
}
