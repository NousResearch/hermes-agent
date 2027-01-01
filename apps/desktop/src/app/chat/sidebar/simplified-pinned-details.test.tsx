// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $portalPinnedSectionOpen, $portalPinnedShowDetails } from '@/store/agent-sidebar-preferences'
import { makeSessionInfo } from '@/test/session-info'

import { SimplifiedPinnedSessions } from './simplified-pinned-sessions'
import { sessionRowKey } from './simplified-session-identity'
import { sessionAgentLabeler, type SimplifiedAgent } from './use-simplified-agents'

const STORAGE_KEY = 'hermes.desktop.portalSidebar.pinnedDetails.global.v1'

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
    $portalPinnedSectionOpen.set(true)
    $portalPinnedShowDetails.set(true)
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
    // A fresh module reads the storage this app instance would see on its next launch; the import
    // must be dynamic because resetModules only reaches modules imported after it.
    const freshDetails = async () => (await import('@/store/agent-sidebar-preferences')).$portalPinnedShowDetails.get()

    vi.resetModules()
    expect(await freshDetails()).toBe(true)

    localStorage.setItem(STORAGE_KEY, 'false')
    vi.resetModules()
    expect(await freshDetails()).toBe(false)

    localStorage.setItem(STORAGE_KEY, 'garbage')
    vi.resetModules()
    expect(await freshDetails()).toBe(true)
  })
})
