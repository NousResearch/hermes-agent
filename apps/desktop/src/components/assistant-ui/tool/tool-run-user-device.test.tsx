import { type ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { clearAllPrompts } from '@/store/prompts'
import { $activeSessionId } from '@/store/session'
import { clearDismissedToolRows } from '@/store/tool-dismiss'
import { $toolDisclosureStates } from '@/store/tool-view'

import { ThreadRuntime } from '../test-utils'
import { Thread } from '../thread'

const createdAt = new Date('2026-06-03T00:00:00.000Z')
const at = (offset: number) => createdAt.getTime() / 1000 + offset

function hostnameRun(
  userDevice: boolean,
  toolName = 'terminal',
  firstExtraArgs: Record<string, unknown> = {}
): ThreadMessage {
  const call = (id: string, args: Record<string, unknown>, offset: number, stdout: string) => ({
    args,
    argsText: JSON.stringify(args),
    completedAt: at(offset + 1),
    result: { exit_code: 0, output: stdout },
    timestamp: at(offset),
    toolCallId: id,
    toolName,
    type: 'tool-call'
  })

  return {
    content: [
      call(
        't1',
        userDevice
          ? { command: 'hostname', device: 'user', ...firstExtraArgs }
          : { command: 'hostname', ...firstExtraArgs },
        1,
        'LAPTOP'
      ),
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

  it('keeps the badge for connector file transfers when folded and expanded', async () => {
    const { container } = renderRun(
      hostnameRun(true, 'connectors__drive__download', {
        hermes_tool_labels: [
          {
            app: 'Google Drive',
            kind: 'connector',
            name: 'connectors__drive__download',
            text: 'Downloading from Google Drive'
          }
        ]
      })
    )

    const summary = await waitFor(() => {
      const el = container.querySelector('[data-slot="aui_turn-work-summary"]')
      expect(el).not.toBeNull()
      return el!
    })
    expect(summary.textContent).toContain('Your computer')
    fireEvent.click(summary.querySelector('button')!)
    const rowTitle = await screen.findByText('Downloading from Google Drive')
    const row = rowTitle.closest('[data-tool-row]')
    expect(row).not.toBeNull()
    expect(row?.querySelector('[data-slot="tool-device-badge"]')).not.toBeNull()
    expect(container.querySelectorAll('[data-tool-row] [data-slot="tool-device-badge"]')).toHaveLength(1)
  })

  it.each(['mcp__probe__select', 'plugin_probe'])('does not mark %s as desktop execution', async toolName => {
    const { container } = renderRun(hostnameRun(true, toolName))

    const summary = await waitFor(() => {
      const el = container.querySelector('[data-slot="aui_turn-work-summary"]')
      expect(el).not.toBeNull()
      return el!
    })
    expect(container.querySelector('[data-slot="tool-device-badge"]')).toBeNull()
    fireEvent.click(summary.querySelector('button')!)
    expect(container.querySelector('[data-tool-row]')).not.toBeNull()
    expect(container.querySelector('[data-slot="tool-device-badge"]')).toBeNull()
  })

  it('shows no badge when every call ran on the agent machine', async () => {
    const { container } = renderRun(hostnameRun(false))

    await screen.findByText(/^Worked/)
    expect(container.querySelectorAll('[data-slot="tool-device-badge"]')).toHaveLength(0)
  })
})
