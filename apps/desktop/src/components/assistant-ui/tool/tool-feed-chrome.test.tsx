import { type ThreadMessage } from '@assistant-ui/react'
import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import { clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { setShowReasoningFromConfig } from '@/store/reasoning-disclosure'
import { $activeSessionId } from '@/store/session'
import { setShowToolActivityFromConfig } from '@/store/tool-activity'
import { $toolDisclosureStates } from '@/store/tool-view'

stubThreadEnvironment()
stubThreadViewportSize()

const SID = 'sess-1'
const createdAt = new Date('2026-06-03T00:00:00.000Z')

// A bridged call (tool_search / tool_call) carries the gateway's labels as `hermes_tool_labels` on
// its args — live, and again in a reloaded transcript (`tui_gateway/session_history.py` attaches them).
const MCP_LABEL = {
  action: 'ha search',
  app: 'Ha',
  emoji: '\u{1F50C}',
  kind: 'mcp',
  name: 'mcp__ha__ha_search',
  preview: '',
  text: 'Ha \u00b7 ha search'
}

function answerOnlyMessage(): ThreadMessage {
  return {
    id: 'assistant-answer-only',
    role: 'assistant',
    content: [
      {
        type: 'reasoning',
        text: 'hidden chain of thought',
        timestamp: createdAt.getTime() / 1000 + 1,
        completedAt: createdAt.getTime() / 1000 + 2
      },
      {
        type: 'tool-call',
        toolCallId: 'read-1',
        toolName: 'read_file',
        args: { path: '/repo/src/status.tsx' },
        argsText: JSON.stringify({ path: '/repo/src/status.tsx' }),
        result: { content: 'export const Status = () => null' }
      },
      {
        type: 'tool-call',
        toolCallId: 'search-1',
        toolName: 'search_files',
        args: { query: 'toolRuns' },
        argsText: JSON.stringify({ query: 'toolRuns' }),
        result: { matches: [] }
      },
      {
        type: 'tool-call',
        toolCallId: 'fail-1',
        toolName: 'terminal',
        args: { command: 'deploy' },
        argsText: JSON.stringify({ command: 'deploy' }),
        isError: true,
        result: { error: 'disk full, act now' }
      },
      {
        type: 'text',
        text: 'final answer only'
      }
    ],
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

const prompt = {
  attachments: [],
  content: [{ text: 'check the status component', type: 'text' }],
  createdAt,
  id: 'user-answer-only',
  metadata: { custom: {} },
  role: 'user'
} as unknown as ThreadMessage

function Harness() {
  return (
    <ThreadRuntime messages={[prompt, answerOnlyMessage()]}>
      <Thread />
    </ThreadRuntime>
  )
}

// Drive the gateway's own tool.complete event through the message stream (the
// store Desktop renders from), then render what it produced. With
// display.tool_progress off the gateway suppresses tool.start, so the completion arrives on its own, and its failure
// sits inside `result`: nothing hand-sets isError on the part.
function completionHarness(payload: Record<string, unknown>) {
  const stream = renderMessageStream(SID)

  const send = (type: GatewayEvent['type'], body: Record<string, unknown> = {}) =>
    act(() => stream.handleEvent({ payload: body, session_id: SID, type }))

  send('message.start')
  send('tool.complete', payload)
  send('message.complete', { text: 'done' })

  return (
    <ThreadRuntime messages={stream.state(SID).messages.map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )
}

beforeEach(() => {
  clearAllPrompts()
  $activeSessionId.set(SID)
  setShowReasoningFromConfig(true)
  setShowToolActivityFromConfig(undefined)
  $toolDisclosureStates.set({})
})

afterEach(() => {
  cleanup()
  clearAllPrompts()
  $activeSessionId.set(null)
  setShowReasoningFromConfig(true)
  setShowToolActivityFromConfig(undefined)
})

describe('tool feed visibility policy', () => {
  it('answer-only (both switches off) hides reasoning and non-essential tool chrome', async () => {
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')
    setApprovalRequest({ command: 'rm -rf /tmp/x', description: 'dangerous command', sessionId: SID })

    const { container } = render(<Harness />)

    expect(await screen.findByText('final answer only')).toBeTruthy()
    expect(container.querySelector('[data-slot="aui_thinking-disclosure"]')).toBeNull()
    expect(container.querySelector('[data-tool-summary]')).toBeNull()
    expect(screen.getByRole('button', { name: /Run/ })).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })

  it('keeps the execution flow while reasoning stays hidden', async () => {
    // Regression for #121524: hiding reasoning hid every tool row. A missing
    // display.tool_progress means on, whatever show_reasoning says.
    setShowReasoningFromConfig(false)

    const { container } = render(<Harness />)

    expect(await screen.findByText('final answer only')).toBeTruthy()
    // The finished turn's work log is the visible flow here, folded into one line.
    fireEvent.click(await screen.findByRole('button', { name: /^Worked/ }))
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(3)
    expect(container.querySelector('[data-slot="aui_thinking-disclosure"]')).toBeNull()
  })

  it('still shows tool chrome when reasoning blocks are on', async () => {
    const { container } = render(<Harness />)

    fireEvent.click(await screen.findByRole('button', { name: /^Worked/ }))
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(3)
    expect(container.querySelector('[data-slot="aui_thinking-disclosure"]')).not.toBeNull()
  })

  it('silences the feed on an explicit off while reasoning blocks stay on', async () => {
    setShowToolActivityFromConfig('off')

    const { container } = render(<Harness />)

    expect(await screen.findByText('final answer only')).toBeTruthy()
    expect(container.querySelector('[data-slot="aui_thinking-disclosure"]')).not.toBeNull()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })

  it('keeps a failed call whose error sits inside result, from a real tool.complete payload', async () => {
    // The gateway's tool.complete never sets a top-level error: a read_file
    // failure rides inside result. The tool-feed gate must still show it.
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')

    const { container } = render(
      completionHarness({
        name: 'read_file',
        tool_id: 'read-fail-1',
        args: { path: '/repo/src/status.tsx' },
        result: { error: 'disk full, act now' }
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    const rows = container.querySelectorAll('[data-tool-row]')
    expect(rows).toHaveLength(1)
  })

  it('keeps a failed terminal call with a non-zero exit_code, from a real tool.complete payload', async () => {
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')

    const { container } = render(
      completionHarness({
        name: 'terminal',
        tool_id: 'term-fail-1',
        args: { command: 'deploy' },
        result: { output: 'Error: deploy failed', exit_code: 1, error: null }
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })

  it('keeps a call that reports success: false, from a real tool.complete payload', async () => {
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')

    const { container } = render(
      completionHarness({
        // Not a card tool: file edits stay visible anyway, so they can't prove the failure path.
        name: 'web_extract',
        tool_id: 'extract-fail-1',
        args: { urls: ['https://example.test'] },
        result: { success: false }
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })

  it('keeps a denied execute_code call, which has no exit_code, from a real tool.complete payload', async () => {
    // code_execution_tool._error_result for a refused approval: blocked, not failed, but the user
    // still has to read that it did not run.
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')

    const { container } = render(
      completionHarness({
        name: 'execute_code',
        tool_id: 'code-denied-1',
        args: { code: 'import shutil; shutil.rmtree("/srv")' },
        result: {
          status: 'error',
          error: 'BLOCKED: User denied execute_code script execution (matched shutil.rmtree).',
          tool_calls_made: 0,
          duration_seconds: 0,
          user_summary: 'You denied this code — it did not run.'
        }
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })

  it('still hides a successful call driven through the same tool.complete mapping', async () => {
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')

    const { container } = render(
      completionHarness({
        name: 'read_file',
        tool_id: 'read-ok-1',
        args: { path: '/repo/src/status.tsx' },
        result: { content: 'export const Status = () => null' }
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0)
  })

  // The labeled rows are tool feed like any other: the same switch owns them. Before the fix they
  // rendered through ConnectorExecution whatever `display.tool_progress` said.
  it('hides a labeled bridge call while the feed is off', async () => {
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')

    const { container } = render(
      completionHarness({
        args: { calls: [{ arguments: {}, name: 'mcp__ha__ha_search' }], hermes_tool_labels: [MCP_LABEL] },
        name: 'tool_call',
        result: { results: [{ data: { ok: true } }] },
        tool_id: 'bridge-ok-1'
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0)
  })

  it('keeps a failed labeled bridge call while the feed is off', async () => {
    setShowReasoningFromConfig(false)
    setShowToolActivityFromConfig('off')

    const { container } = render(
      completionHarness({
        args: {
          calls: [{ arguments: {}, name: 'mcp__ha__ha_config_set_helper' }],
          hermes_tool_labels: [MCP_LABEL]
        },
        name: 'tool_call',
        result: { results: [{ error: 'unknown helper' }] },
        tool_id: 'bridge-fail-1'
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })

  it('renders a labeled bridge call while the feed is on', async () => {
    const { container } = render(
      completionHarness({
        args: { calls: [{ arguments: {}, name: 'mcp__ha__ha_search' }], hermes_tool_labels: [MCP_LABEL] },
        name: 'tool_call',
        result: { results: [{ data: { ok: true } }] },
        tool_id: 'bridge-on-1'
      })
    )

    expect(await screen.findByText('done')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })
})
