// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import * as preferences from '@/store/agent-sidebar-preferences'
import { makeSessionInfo } from '@/test/session-info'

import { SimplifiedPinnedSessions } from './simplified-pinned-sessions'
import { sessionRowKey } from './simplified-session-identity'
import { sessionAgentLabeler, type SimplifiedAgent } from './use-simplified-agents'

type BooleanAtom = { get: () => boolean; set: (value: boolean) => void }

const STORAGE_KEY = 'hermes.desktop.portalSidebar.pinnedDetails.global.v1'

// Read through the module namespace so the file still loads where the preference does not exist.
const showDetailsOf = (module: object) => Reflect.get(module, '$portalPinnedShowDetails') as BooleanAtom | undefined

const noop = () => {}

const agent = (connectionId: string, gateway: string): SimplifiedAgent => ({
  connectionId,
  gateway,
  id: JSON.stringify([connectionId, 'default']),
  label: 'Hermes',
  profile: 'default'
})

const chat = (id: string, connectionId: string) =>
  makeSessionInfo({ connection_id: connectionId, id, profile: 'default', title: `Chat ${id}` })

/** Two pinned chats on two machines: real rows, each naming its agent and machine. */
function renderPinned() {
  const sessions = [chat('a', 'laptop'), chat('b', 'server')]

  render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedPinnedSessions
            activeSessionId={null}
            agentLabel={sessionAgentLabeler([agent('laptop', 'Laptop'), agent('server', 'Build server')], 'laptop')}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set(sessions.map(row => sessionRowKey(row)))}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

const eye = () => screen.queryByTestId('portal-pinned-details-toggle')

const rowDetails = () =>
  [...window.document.querySelectorAll('[data-slot="pinned-section"] .portal-session-meta-agent')].map(
    node => node.textContent
  )

describe('Pinned eye: agent and machine on each row', () => {
  beforeEach(() => {
    preferences.$portalPinnedSectionOpen.set(true)
    showDetailsOf(preferences)?.set(true)
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
  })

  it('hides each row’s agent and machine and brings them back', () => {
    renderPinned()
    expect(rowDetails()).toEqual(['Hermes · Laptop', 'Hermes · Build server'])
    const hideLabel = eye()?.getAttribute('aria-label')

    fireEvent.click(eye() as HTMLElement)
    expect(rowDetails()).toEqual([])
    // The control names the action it will take next.
    expect(eye()?.getAttribute('aria-label')).not.toBe(hideLabel)
    expect(localStorage.getItem(STORAGE_KEY)).toBe('false')

    fireEvent.click(eye() as HTMLElement)
    expect(rowDetails()).toEqual(['Hermes · Laptop', 'Hermes · Build server'])
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull()
  })

  it('starts shown, restores a hidden choice, and only an explicit false hides', async () => {
    vi.resetModules()
    expect(showDetailsOf(await import('@/store/agent-sidebar-preferences'))?.get()).toBe(true)

    localStorage.setItem(STORAGE_KEY, 'false')
    vi.resetModules()
    expect(showDetailsOf(await import('@/store/agent-sidebar-preferences'))?.get()).toBe(false)

    localStorage.setItem(STORAGE_KEY, 'garbage')
    vi.resetModules()
    expect(showDetailsOf(await import('@/store/agent-sidebar-preferences'))?.get()).toBe(true)
  })
})
