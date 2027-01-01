import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import * as sessions from '@/api/sessions'
import { $pluginRecords } from '@/contrib/plugins-store'
import { $lastRoster } from '@/plugins/hermes-bots/data'
import { bindRosterReads } from '@/plugins/hermes-bots/roster-actions'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $unseenBotReplies } from '@/store/session-unread'

import { useAgentBotChat } from './simplified-bot-chat-row'

const agent = {
  id: 'remote-alpha',
  profile: 'alpha',
  label: 'Alpha',
  gateway: 'Work',
  connectionId: 'remote',
  connectionKind: 'ssh' as const,
  targetProfile: 'alpha'
}

function State() {
  return <output>{useAgentBotChat(agent).state}</output>
}

// What a freshly loaded window knows: nothing but the roster's page.
const roster = (count: number): RosterRow[] => [
  {
    canonical_session: {
      id: 'chat',
      last_active: 200,
      last_read_at: 120,
      message_count: count,
      unread: true
    },
    connectionId: 'remote',
    name: 'alpha',
    sourceScoped: true,
    targetProfile: 'alpha'
  } as RosterRow
]

const lastRow = (row: Record<string, unknown>) =>
  vi.spyOn(sessions, 'getSessionMessages').mockResolvedValue({
    session_id: 'chat',
    messages: [{ id: 1, role: 'assistant', ...row }],
    pagination: { order: 'latest' }
  } as never)

let stop: () => void

beforeEach(() => {
  $unseenBotReplies.set({})
  $pluginRecords.set({
    'hermes-bots': {
      id: 'hermes-bots',
      kind: 'bundled',
      name: 'Bot Mode',
      status: 'loaded'
    }
  })
  stop = bindRosterReads()
})

afterEach(() => {
  stop()
  cleanup()
  vi.restoreAllMocks()
  $lastRoster.set([])
  $pluginRecords.set({})
})

it('says unread for a reply that arrived while this window was closed or reloading', async () => {
  lastRow({ content: 'Done.' })
  render(<State />)
  act(() => $lastRoster.set(roster(2)))

  await waitFor(() => expect(screen.getByRole('status').textContent).toBe('unread'))
})

it('does not say unread while the last message is still calling a tool, as on a pending approval', async () => {
  const read = lastRow({
    content: 'I will run that.',
    tool_calls: [{ id: 'call-1' }]
  })
  render(<State />)
  await act(async () => $lastRoster.set(roster(3)))

  expect(read).toHaveBeenCalled()
  expect(screen.getByRole('status').textContent).toBe('idle')
})
