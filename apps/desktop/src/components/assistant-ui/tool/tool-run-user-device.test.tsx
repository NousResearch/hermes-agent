import { type ThreadMessage } from '@assistant-ui/react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { clearAllPrompts } from '@/store/prompts'
import { $activeSessionId } from '@/store/session'
import { clearDismissedToolRows } from '@/store/tool-dismiss'
import { $toolDisclosureStates } from '@/store/tool-view'

import { ThreadRuntime } from '../test-utils'
import { Thread } from '../thread'

const createdAt = new Date('2026-06-03T00:00:00.000Z')
const at = (offset: number) => createdAt.getTime() / 1000 + offset

/** A settled two-call run: one terminal call on the user's computer, one on the agent's machine. */
function hostnameRun(userDevice: boolean): ThreadMessage {
  const call = (id: string, args: Record<string, unknown>, offset: number, stdout: string) => ({
    args,
    argsText: JSON.stringify(args),
    completedAt: at(offset + 1),
    result: { exit_code: 0, output: stdout },
    timestamp: at(offset),
    toolCallId: id,
    toolName: 'terminal',
    type: 'tool-call'
  })

  return {
    content: [
      call('t1', userDevice ? { command: 'hostname', device: 'user' } : { command: 'hostname' }, 1, 'LAPTOP'),
      call('t2', { command: 'hostname' }, 3, 'hermes-cloud-vm')
    ],
    createdAt,
    id: 'assistant-hostname-run',
    metadata: { custom: {}, steps: [], unstable_annotations: [], unstable_data: [], unstable_state: null },
    role: 'assistant',
    status: { reason: 'stop', type: 'complete' }
  } as unknown as ThreadMessage
}

const prompt = {
  attachments: [],
  content: [{ text: 'what is the hostname?', type: 'text' }],
  createdAt,
  id: 'user-hostname',
  metadata: { custom: {} },
  role: 'user'
} as unknown as ThreadMessage

const renderRun = (message: ThreadMessage) =>
  render(
    <ThreadRuntime messages={[prompt, message]}>
      <Thread />
    </ThreadRuntime>
  )

beforeEach(() => {
  clearAllPrompts()
  $activeSessionId.set('sess-1')
  $toolDisclosureStates.set({})
  clearDismissedToolRows()
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
})

describe('a folded turn that acted on the user computer', () => {
  it('shows the "Your computer" badge on its folded line, not only inside the hidden rows', async () => {
    const { container } = renderRun(hostnameRun(true))

    await screen.findByText(/^Worked/)
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0)
    expect(container.querySelectorAll('[data-slot="tool-device-badge"]')).toHaveLength(1)
  })

  it('shows no badge when every call ran on the agent machine', async () => {
    const { container } = renderRun(hostnameRun(false))

    await screen.findByText(/^Worked/)
    expect(container.querySelectorAll('[data-slot="tool-device-badge"]')).toHaveLength(0)
  })
})
