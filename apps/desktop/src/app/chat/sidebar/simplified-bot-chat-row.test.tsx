import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $pluginRecords, type PluginStatus } from '@/contrib/plugins-store'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { $lastRoster } from '@/plugins/hermes-bots/data'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { botWorkspaceOwnerKey } from '@/plugins/hermes-bots/routing'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import * as profile from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'
import { $userSessionOpenRevision, _resetUserSessionOpenForTests } from '@/store/session-open-intent'
import { $sessionTiles } from '@/store/session-states'

import { SimplifiedBotChatRow } from './simplified-bot-chat-row'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))

const agent = {
  id: 'remote-alpha',
  profile: 'alpha',
  label: 'Alpha',
  gateway: 'Work',
  connectionId: 'remote',
  connectionKind: 'ssh' as const,
  targetProfile: 'actual-alpha'
}

const botMode = (status: PluginStatus) =>
  $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status } })

beforeEach(() => {
  botMode('loaded')
  _resetUserSessionOpenForTests()
})

afterEach(() => {
  vi.useRealTimers()
  cleanup()
  vi.clearAllMocks()
  $lastRoster.set([])
  $sessionTiles.set([])
  $openBotChat.set(null)
  $pendingBotOpen.set(null)
  $selectedStoredSessionId.set(null)
  $pluginRecords.set({})
})

it('shows a truncated name in full beside the row, not over the row above', () => {
  vi.useFakeTimers()
  render(<SimplifiedBotChatRow agent={agent} />)
  const name = screen.getByText(agent.label)
  Object.defineProperties(name, { scrollWidth: { value: 240 }, clientWidth: { value: 120 } })

  act(() => {
    fireEvent.pointerEnter(name)
    vi.advanceTimersByTime(400)
  })

  const tip = screen.getByRole('tooltip')
  expect(tip.textContent).toContain(agent.label)
  expect(tip.closest('[data-slot="tooltip-content"]')!.getAttribute('data-side')).toBe('right')
})

it('only opens on click and preserves the exact gateway and target profile', () => {
  render(<SimplifiedBotChatRow agent={agent} />)
  expect(openRosterBot).not.toHaveBeenCalled()
  const row = screen.getByRole('button', { name: 'Alpha' })
  fireEvent.click(row)
  expect(openRosterBot).toHaveBeenCalledWith(
    expect.objectContaining({
      name: 'alpha',
      connectionId: 'remote',
      connectionKind: 'ssh',
      targetProfile: 'actual-alpha',
      sourceScoped: true
    }),
    // A failed open's toast names the agent as this row does.
    { label: 'Alpha' }
  )
})

it('does not record an explicit open before openRosterBot fronts or opens the chat', () => {
  render(<SimplifiedBotChatRow agent={agent} />)
  const before = $userSessionOpenRevision.get()
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }))

  // Cold opens record via openSession after prepareBotSource succeeds, and
  // already-open fronts record inside focusWorkspaceOwnerSessionTile; tapping
  // must not fold the narrow drawer prematurely while connecting or on error.
  expect($userSessionOpenRevision.get()).toBe(before)
  expect(openRosterBot).toHaveBeenCalledTimes(1)
})

it('shows progress and selection only on the matching owner and focused canonical chat', () => {
  render(
    <>
      <SimplifiedBotChatRow agent={agent} />
      <SimplifiedBotChatRow agent={{ ...agent, connectionId: 'other' }} />
    </>
  )
  const [row, other] = screen.getAllByRole('button', { name: 'Alpha' })
  act(() => $pendingBotOpen.set({ generation: 1, key: 'remote::alpha' }))
  expect(row.getAttribute('aria-busy')).toBe('true')
  // The spinner is smaller than the avatar it stands in for: its slot has to centre it.
  expect(row.querySelector('.codicon')?.parentElement?.className).toContain('place-items-center')
  expect(other.hasAttribute('disabled')).toBe(false)
  fireEvent.click(row)
  expect(openRosterBot).not.toHaveBeenCalled()
  act(() => {
    $pendingBotOpen.set(null)
    $selectedStoredSessionId.set('tip')
    $openBotChat.set({ key: 'remote::alpha', openedRegistryId: 'root', openedSessionId: 'tip' })
  })
  expect(row.getAttribute('aria-current')).toBe('page')
  expect(other.hasAttribute('aria-current')).toBe(false)
  act(() => $selectedStoredSessionId.set('side-chat'))
  expect(row.hasAttribute('aria-current')).toBe(false)
})

it('highlights a canonical tab after its temporary open claim is released', () => {
  $sessionTiles.set([
    {
      storedSessionId: 'canonical-tip',
      workspaceMode: 'bots',
      workspaceOwnerKey: botWorkspaceOwnerKey({ name: 'alpha', connectionId: 'remote', sourceScoped: true }),
      workspaceTabTitle: 'Bot Chat'
    }
  ])
  render(<SimplifiedBotChatRow agent={agent} />)
  act(() => $selectedStoredSessionId.set('canonical-tip'))
  expect(screen.getByRole('button', { name: 'Alpha' }).getAttribute('aria-current')).toBe('page')
  act(() => $selectedStoredSessionId.set('other'))
  expect(screen.getByRole('button', { name: 'Alpha' }).hasAttribute('aria-current')).toBe(false)
  act(() => $selectedStoredSessionId.set('canonical-tip'))
  expect(screen.getByRole('button', { name: 'Alpha' }).getAttribute('aria-current')).toBe('page')
})

it('forwards canonical_session from the live roster when opening a Bot Chat', () => {
  $lastRoster.set([
    {
      canonical_session: { id: 'canonical-1', last_active: 100, resolved_id: 'tip-2' },
      connectionId: 'remote',
      name: 'alpha',
      sourceScoped: true,
      targetProfile: 'actual-alpha'
    } as RosterRow,
    {
      canonical_session: { id: 'local-bot-chat', last_active: 50 },
      name: 'home'
    } as RosterRow
  ])

  render(
    <>
      <SimplifiedBotChatRow agent={agent} />
      <SimplifiedBotChatRow
        agent={{
          id: 'local-home',
          profile: 'home',
          label: 'Home',
          gateway: 'This device',
          connectionId: 'local',
          connectionKind: 'local',
          targetProfile: 'home'
        }}
      />
    </>
  )

  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }))
  expect(openRosterBot).toHaveBeenCalledWith(
    expect.objectContaining({
      canonical_session: { id: 'canonical-1', last_active: 100, resolved_id: 'tip-2' },
      name: 'alpha',
      connectionId: 'remote',
      targetProfile: 'actual-alpha'
    }),
    { label: 'Alpha' }
  )

  fireEvent.click(screen.getByRole('button', { name: 'Home' }))
  expect(openRosterBot).toHaveBeenCalledWith(
    expect.objectContaining({
      canonical_session: { id: 'local-bot-chat', last_active: 50 },
      name: 'home',
      connectionId: 'local',
      targetProfile: 'home'
    }),
    { label: 'Home' }
  )
})

it.each(['disabled', 'error'] as const)('starts a normal chat with the agent when Bot Mode is %s', status => {
  const start = vi.spyOn(profile, 'newSessionInAgent').mockImplementation(() => Promise.resolve())
  botMode(status)
  render(<SimplifiedBotChatRow agent={agent} />)
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }))

  expect(openRosterBot).not.toHaveBeenCalled()
  expect(start).toHaveBeenCalledExactlyOnceWith({
    connectionId: 'remote',
    profile: 'alpha',
    targetProfile: 'actual-alpha'
  })
})

it('shows only the bare chat count on a slim or rows card while a screen reader still hears the whole line', () => {
  $lastRoster.set([
    { connectionId: 'remote', description: 'Writes the docs', name: 'alpha', sourceScoped: true } as RosterRow
  ])
  render(
    <>
      <SimplifiedBotChatRow agent={agent} count="3" fallbackSummary="3 chats" />
      <SimplifiedBotChatRow agent={{ ...agent, connectionId: 'other' }} count="" fallbackSummary="No chats yet" />
    </>
  )
  const [counted, empty] = screen.getAllByRole('button', { name: 'Alpha' })

  expect(counted.querySelector('.portal-agent-subtitle [aria-hidden]')?.textContent).toBe('3')
  expect(counted.textContent).not.toContain('Writes the docs')
  expect(screen.getByRole('button', { description: '3 chats' })).toBe(counted)
  expect(empty.querySelector('.portal-agent-subtitle [aria-hidden]')?.textContent).toBe('')
  expect(screen.getByRole('button', { description: 'No chats yet' })).toBe(empty)
})
