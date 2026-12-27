import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache, toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { renderMessageStream } from './test-harness'

const SID = 'interim-preservation'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('keeps an explanation before a sign-in call visible when work folds, live and on reload', async () => {
  stubThreadEnvironment()
  stubThreadViewportSize()
  const stream = renderMessageStream(SID)
  const emit = (type: GatewayEvent['type'], payload: GatewayEvent['payload']) =>
    act(() => stream.handleEvent({ type, payload, session_id: SID }))
  const detail = 'The controls can take longer to refresh than the request timeout. '.repeat(5).trim()
  const answer = 'The refresh timed out.\n\nYour queued message was saved.'
  const notice = 'Please sign in again.'
  const rows: SessionMessage[] = [{ id: 1, role: 'user', content: 'What happened?', timestamp: 1 }]

  stream.states.set(SID, { ...stream.state(), messages: toChatMessages(rows) })
  await emit('message.start', {})
  for (const [id, name, text] of [
    [2, 'terminal', 'Checking.'],
    [4, 'read_file', detail],
    [6, 'login', answer]
  ] as const) {
    await emit('message.interim', { text, already_streamed: false, timestamp: id })
    await emit('tool.start', { name, tool_id: name, args: {} })
    await emit('tool.complete', { name, tool_id: name, result: 'ok' })
    rows.push(
      {
        id,
        role: 'assistant',
        content: text,
        timestamp: id,
        tool_calls: [{ id: name, type: 'function', function: { name, arguments: '{}' } }]
      },
      { id: id + 1, role: 'tool', content: 'ok', tool_call_id: name, tool_name: name, timestamp: id + 1 }
    )
  }
  await emit('message.complete', {
    text: notice,
    persisted_turn: { row_ids: [1, 2, 3, 4, 5, 6, 7, 8], user_row_id: 1, final_assistant_row_id: 8, complete: true }
  })
  rows.push({ id: 8, role: 'assistant', content: notice, timestamp: 8 })

  for (const messages of [stream.state().messages, toChatMessages(rows)]) {
    const drawn = coalesceToolOnlyAssistants(messages, createToolMergeCache()).map(toRuntimeMessage)
    const view = render(
      <ThreadRuntime messages={drawn}>
        <Thread />
      </ThreadRuntime>
    )
    // One line per call, each after the text that came before it.
    const toggles = await waitFor(() => {
      const found = view.container.querySelectorAll<HTMLElement>('[data-slot="aui_turn-work-summary"] [aria-expanded="false"]')
      expect(found).toHaveLength(3)

      return [...found]
    })

    expect(view.container.textContent).toContain(notice)
    expect(view.container.textContent).toContain(detail)
    expect(view.getAllByText('Checking.')).toHaveLength(1)
    const explanation = view.getByText('Your queued message was saved.')
    expect(
      explanation
        .closest('[data-slot="aui_assistant-message-root"]')
        ?.querySelector('[data-slot="aui_work-folded-message"]')
    ).toBeNull()
    toggles.forEach(toggle => fireEvent.click(toggle))
    expect(view.container.textContent).toContain('Checking.')
    expect(view.getAllByText('Your queued message was saved.')).toHaveLength(1)
    toggles.forEach(toggle => fireEvent.click(toggle))
    expect(view.getAllByText('Checking.')).toHaveLength(1)
    expect(view.container.textContent).toContain('Your queued message was saved.')
    view.unmount()
  }
})

describe('intermediate assistant text survives Desktop lifecycle boundaries', () => {
  it.each(['message.complete', 'message.interim'] as const)(
    'keeps pre-tool text when %s settles the next response',
    async terminal => {
      const stream = renderMessageStream(SID)

      const emit = async (type: GatewayEvent['type'], payload: GatewayEvent['payload']) => {
        await act(() => stream.handleEvent({ type, payload, session_id: SID }))
      }

      await emit('message.start', {})
      await emit('message.delta', { text: 'Checking the files.', timestamp: 1 })
      // Missing/disabled interim delivery must not make this older model response
      // disposable when the later model response is finalized.
      await emit('tool.start', { tool_id: 'call-1', name: 'terminal', args: { command: 'pwd' }, timestamp: 2 })
      await emit('tool.complete', { tool_id: 'call-1', name: 'terminal', result: 'ok', timestamp: 3 })
      await emit('message.delta', { text: 'Partial answer', timestamp: 4 })
      await emit(terminal, { text: 'The result is ready.', timestamp: 5 })
      const messages = stream.state().messages
      const visible = messages.map(chatMessageText).join('\n')
      expect(visible).toContain('Checking the files.')
      expect(visible).toContain('The result is ready.')
      expect(visible).not.toContain('Partial answer')
      expect(messages.flatMap(message => message.parts).filter(part => part.type === 'tool-call')).toHaveLength(1)
      expect(stream.state().busy).toBe(terminal === 'message.interim')
    }
  )

  it('preserves the same public commentary on live → stored history projection', async () => {
    const stream = renderMessageStream(SID)

    const emit = async (type: GatewayEvent['type'], payload: GatewayEvent['payload']) => {
      await act(() => stream.handleEvent({ type, payload, session_id: SID }))
    }

    await emit('message.start', {})
    await emit('reasoning.delta', { text: 'Real reasoning.', timestamp: 1 })
    await emit('message.interim', { text: 'I will inspect the files.', already_streamed: false, timestamp: 2 })
    await emit('tool.start', { tool_id: 'call-1', name: 'terminal', args: { command: 'pwd' }, timestamp: 3 })
    await emit('tool.complete', { tool_id: 'call-1', name: 'terminal', result: 'ok', timestamp: 4 })
    await emit('message.delta', { text: 'All checks passed.', timestamp: 5 })
    await emit('message.complete', { text: 'All checks passed.', timestamp: 6 })

    const items = [
      {
        type: 'message',
        role: 'assistant',
        phase: 'commentary',
        content: [{ type: 'output_text', text: 'I will inspect the files.' }]
      }
    ]

    const rows: SessionMessage[] = [
      {
        role: 'assistant',
        content: '',
        timestamp: 1,
        reasoning: 'Real reasoning.\n\nI will inspect the files.',
        display_reasoning: 'Real reasoning.',
        display_commentary: ['I will inspect the files.'],
        codex_message_items: JSON.stringify(items),
        tool_calls: [
          { id: 'call-1', type: 'function', function: { name: 'terminal', arguments: '{"command":"pwd"}' } }
        ]
      },
      { role: 'tool', content: 'ok', tool_call_id: 'call-1', name: 'terminal', timestamp: 4 },
      { role: 'assistant', content: 'All checks passed.', timestamp: 5 }
    ]

    const texts = (messages: ReturnType<typeof toChatMessages>) =>
      messages
        .flatMap(message => message.parts.flatMap(part => (part.type === 'text' ? [part.text.trim()] : [])))
        .filter(Boolean)

    const live = texts(stream.state().messages)
    const restored = texts(toChatMessages(rows))
    expect(live).toEqual(['I will inspect the files.', 'All checks passed.'])
    expect(restored).toEqual(live)
    expect(restored.join('')).not.toContain('Real reasoning.')

    const restoredReasoning = toChatMessages(rows)
      .flatMap(message => message.parts)
      .filter(part => part.type === 'reasoning')
      .map(part => part.text)

    expect(restoredReasoning).toEqual(['Real reasoning.'])

    expect(
      toChatMessages(rows)
        .flatMap(message => message.parts)
        .filter(part => part.type === 'tool-call')
    ).toHaveLength(1)
  })
})
