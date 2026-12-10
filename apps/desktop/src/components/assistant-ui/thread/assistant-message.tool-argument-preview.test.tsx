// @vitest-environment jsdom
// The streamed tool-argument preview builds INSIDE the live assistant turn (the transcript), at the end of
// the turn's content, not in an overlay above the composer.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { handleToolArgumentsDeltaEvent } from '@/app/session/hooks/use-message-stream/gateway-event/tools'
import type { GatewayEventContext } from '@/app/session/hooks/use-message-stream/gateway-event/types'
import { registry } from '@/contrib/registry'
import { TOOL_ARGUMENT_RENDERER_AREA, type ToolArgumentRendererContribution } from '@/lib/tool-argument-renderers'
import { $activeSessionId } from '@/store/session'
import { clearToolArgumentsForSession } from '@/store/tool-arguments'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

const SID = 'inline-preview-session'
const createdAt = new Date('2026-05-01T00:00:00.000Z')

stubThreadEnvironment()

const message = (id: string, role: 'assistant' | 'user', text: string): ThreadMessage =>
  ({
    id,
    role,
    content: [{ type: 'text', text }],
    ...(role === 'assistant' ? { status: { type: 'running' } } : { attachments: [] }),
    createdAt,
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  }) as unknown as ThreadMessage

function Harness({ messages }: { messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages,
    isRunning: true,
    onNew: async () => {}
  })

  return (
    <MemoryRouter>
      <AssistantRuntimeProvider runtime={runtime}>
        <Thread />
      </AssistantRuntimeProvider>
    </MemoryRouter>
  )
}

const delta = (seq: number, fragment: string, offset: number, callKey = 'index:0:call-1') => ({
  seq,
  type: 'tool.arguments.delta' as const,
  payload: {
    session_id: SID,
    plugin_id: 'genui-reader',
    turn_id: 'turn-inline',
    call_key: callKey,
    call_index: 0,
    call_id: callKey,
    tool_name: 'show_blocks',
    fragment,
    offset,
    final: false,
    aborted: false
  }
})

afterEach(() => {
  cleanup()
  clearToolArgumentsForSession(SID)
  $activeSessionId.set(null)
})

describe('streamed tool-argument preview placement', () => {
  it('draws inside the last assistant message, after its text, and nowhere else in the thread', async () => {
    $activeSessionId.set(SID)
    const off = registry.register({
      id: 'genui-reader:in-progress',
      area: TOOL_ARGUMENT_RENDERER_AREA,
      source: 'plugin:genui-reader',
      data: {
        tools: ['show_blocks'],
        render: props => <div data-testid="argument-preview">{props.argumentsText}</div>
      } satisfies ToolArgumentRendererContribution
    })

    try {
      const { container } = render(
        <Harness messages={[message('u1', 'user', 'make a board'), message('a1', 'assistant', 'Here it comes')]} />
      )
      await screen.findByText('Here it comes')

      act(() => {
        handleToolArgumentsDeltaEvent({
          event: delta(1, '{"blocks":[', 0),
          sessionId: SID,
          deps: { upsertToolCall: () => {} }
        } as unknown as GatewayEventContext)
      })

      const slots = container.querySelectorAll('[data-slot="tool-argument-preview"]')
      expect(slots).toHaveLength(1)
      const content = container.querySelector('[data-slot="aui_assistant-message-content"]')
      expect(content?.contains(slots[0])).toBe(true)
      // after the turn's own text, in the normal flow (not the absolute overlay above the composer)
      const text = screen.getByText('Here it comes')
      expect(text.compareDocumentPosition(slots[0]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
      expect((slots[0] as HTMLElement).className).not.toContain('absolute')
      expect(screen.getByTestId('argument-preview').textContent).toBe('{"blocks":[')
    } finally {
      off()
    }
  })

  it('draws the preview once, in the live end of the thread, not under earlier finished replies', async () => {
    $activeSessionId.set(SID)
    const off = registry.register({
      id: 'genui-reader:in-progress',
      area: TOOL_ARGUMENT_RENDERER_AREA,
      source: 'plugin:genui-reader',
      data: {
        tools: ['show_blocks'],
        render: props => <div data-testid="argument-preview">{props.argumentsText}</div>
      } satisfies ToolArgumentRendererContribution
    })

    try {
      const { container } = render(
        <Harness
          messages={[
            message('u1', 'user', 'first question'),
            message('a1', 'assistant', 'first answer'),
            message('u2', 'user', 'make a board'),
            message('a2', 'assistant', 'second answer')
          ]}
        />
      )
      await screen.findByText('second answer')

      act(() => {
        handleToolArgumentsDeltaEvent({ event: delta(1, '{"blocks":[', 0), sessionId: SID, deps: { upsertToolCall: () => {} } } as unknown as GatewayEventContext)
      })

      const slots = container.querySelectorAll('[data-slot="tool-argument-preview"]')
      expect(slots).toHaveLength(1)
      const roots = [...container.querySelectorAll('[data-slot="aui_assistant-message-root"]')]
      expect(roots).toHaveLength(2)
      expect(roots[1]!.contains(slots[0]!)).toBe(true)
      expect(roots[0]!.contains(slots[0]!)).toBe(false)
    } finally {
      off()
    }
  })

  it('draws one preview per streamed call, in call order, in the same turn', async () => {
    $activeSessionId.set(SID)
    const off = registry.register({
      id: 'genui-reader:in-progress',
      area: TOOL_ARGUMENT_RENDERER_AREA,
      source: 'plugin:genui-reader',
      data: {
        tools: ['show_blocks'],
        render: props => <div data-testid="argument-preview">{props.callKey}</div>
      } satisfies ToolArgumentRendererContribution
    })

    try {
      render(<Harness messages={[message('u1', 'user', 'two boards'), message('a1', 'assistant', 'ok')]} />)
      await screen.findByText('ok')

      act(() => {
        for (const [i, key] of ['index:0:a', 'index:1:b'].entries()) {
          handleToolArgumentsDeltaEvent({
            event: delta(i + 1, '{', 0, key),
            sessionId: SID,
            deps: { upsertToolCall: () => {} }
          } as unknown as GatewayEventContext)
        }
      })

      expect(screen.getAllByTestId('argument-preview').map(node => node.textContent)).toEqual([
        'index:0:a',
        'index:1:b'
      ])
    } finally {
      off()
    }
  })
})
