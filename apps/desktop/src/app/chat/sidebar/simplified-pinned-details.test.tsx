// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import {
  $portalPinnedSectionOpen,
  $portalPinnedShowDetails,
  $portalPinnedSortKey
} from '@/store/agent-sidebar-preferences'
import { stubMenuDomApis } from '@/test/jsdom'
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
function renderPinned(
  onReorder = noop,
  sessions = [
    { ...chat('a', 'laptop'), last_active: 100 },
    { ...chat('b', 'server'), last_active: 200 }
  ]
) {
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
            onReorder={onReorder}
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

const choose = async (name: string) => {
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Ordering' }), { button: 0, ctrlKey: false })
  fireEvent.click(await screen.findByRole('menuitemradio', { name }))
}

const eye = () => screen.queryByTestId('portal-pinned-details-toggle')

const rowDetails = () =>
  [...window.document.querySelectorAll('[data-slot="pinned-section"] .portal-session-meta-agent')].map(
    node => node.textContent
  )

describe('Pinned section', () => {
  beforeEach(() => {
    $portalPinnedSortKey.set('manual')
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

  it('orders pins by activity only on request and leaves manual moves to Manual', async () => {
    stubMenuDomApis()
    const reorder = vi.fn()
    renderPinned(reorder)

    expect(rowDetails()).toEqual(['Hermes · Laptop', 'Hermes · Build server'])
    await choose('Updated')
    expect(rowDetails()).toEqual(['Hermes · Build server', 'Hermes · Laptop'])
    fireEvent.keyDown(screen.getByText('Chat a'), { altKey: true, key: 'ArrowUp' })
    expect(reorder).not.toHaveBeenCalled()

    await choose('Manual')
    expect(rowDetails()).toEqual(['Hermes · Laptop', 'Hermes · Build server'])
    fireEvent.keyDown(screen.getByText('Chat b'), { altKey: true, key: 'ArrowUp' })
    expect(reorder).toHaveBeenCalledOnce()
  })

  it('raises the whole pinned conversation when its branch is the most recent chat', async () => {
    stubMenuDomApis()
    renderPinned(noop, [
      { ...chat('branch', 'laptop'), _branched_from: 'parent', last_active: 300 },
      { ...chat('other', 'server'), last_active: 200 },
      { ...chat('parent', 'laptop'), last_active: 100 }
    ])
    const first = () => window.document.querySelector('[data-slot="session-title"]')?.textContent

    expect(first()).toBe('Chat other')
    await choose('Updated')
    expect(first()).toBe('Chat parent')
    await choose('Manual')
    expect(first()).toBe('Chat other')
  })

  it('keeps Updated branch raising isolated when two gateways pin chats with the same id', async () => {
    stubMenuDomApis()
    renderPinned(noop, [
      { ...chat('parent', 'server'), last_active: 100, title: 'Server parent' },
      { ...chat('other', 'server'), last_active: 300, title: 'Server other' },
      { ...chat('branch', 'laptop'), _branched_from: 'parent', last_active: 200, title: 'Laptop branch' },
      { ...chat('parent', 'laptop'), last_active: 400, title: 'Laptop parent' }
    ])
    const titles = () =>
      Array.from(window.document.querySelectorAll('[data-slot="session-title"]'), node => node.textContent)

    await choose('Updated')
    expect(titles()).toEqual(['Laptop parent', 'Laptop branch', 'Server other', 'Server parent'])
  })

  it('offers Name ordering for pins and hands dragging back to Manual', async () => {
    stubMenuDomApis()
    const reorder = vi.fn()
    renderPinned(reorder, [
      { ...chat('zulu', 'laptop'), last_active: 100, title: 'Zulu' },
      { ...chat('alpha', 'server'), last_active: 200, title: 'Alpha' }
    ])
    const titles = () =>
      Array.from(window.document.querySelectorAll('[data-slot="session-title"]'), node => node.textContent)

    expect(titles()).toEqual(['Zulu', 'Alpha'])
    await choose('Name')
    expect(titles()).toEqual(['Alpha', 'Zulu'])
    fireEvent.keyDown(screen.getByText('Alpha'), { altKey: true, key: 'ArrowUp' })
    expect(reorder).not.toHaveBeenCalled()

    await choose('Manual')
    expect(titles()).toEqual(['Zulu', 'Alpha'])
    fireEvent.keyDown(screen.getByText('Alpha'), { altKey: true, key: 'ArrowUp' })
    expect(reorder).toHaveBeenCalledOnce()
  })

  it('reads a stored legacy activity boolean as Updated and keeps Name', async () => {
    const KEY = 'hermes.desktop.portalSidebar.pinnedByActivity.global.v1'
    const freshSort = async () => (await import('@/store/agent-sidebar-preferences')).$portalPinnedSortKey.get()

    localStorage.setItem(KEY, 'true')
    vi.resetModules()
    expect(await freshSort()).toBe('updated')

    localStorage.setItem(KEY, 'false')
    vi.resetModules()
    expect(await freshSort()).toBe('manual')

    localStorage.setItem(KEY, 'name')
    vi.resetModules()
    expect(await freshSort()).toBe('name')
  })
})
