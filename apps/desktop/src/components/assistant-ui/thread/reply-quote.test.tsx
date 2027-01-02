// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { markActiveComposer, onComposerInsertRequest } from '@/app/chat/composer/focus'
import { ComposerReplyBar } from '@/app/chat/composer/reply-bar'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { expandComposerQuotes } from '@/lib/composer-quote'
import {
  $replyTargets,
  clearReplyTarget,
  migrateReplyTarget,
  replyTargetFor,
  setReplyTarget
} from '@/store/reply-target'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const SCOPE = { ...MAIN_COMPOSER_SCOPE, sessionKey: 'chat-1' }

function Harness({ messages, onRestoreToMessage }: { messages: ThreadMessage[]; onRestoreToMessage?: () => void }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages,
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <ComposerScopeProvider value={SCOPE}>
      <AssistantRuntimeProvider runtime={runtime}>
        <Thread onRestoreToMessage={onRestoreToMessage} sessionKey="chat-1" />
      </AssistantRuntimeProvider>
    </ComposerScopeProvider>
  )
}

beforeEach(() => {
  $replyTargets.set({})
  markActiveComposer('main')
  Element.prototype.scrollIntoView = vi.fn()
})

afterEach(() => {
  cleanup()
  clearReplyTarget('chat-1')
  clearReplyTarget('chat-2')
})

describe('reply / quote-reply (HADESK-838)', () => {
  it('quotes the whole user message into the composer that owns it', async () => {
    const inserts: Array<{ target: string; text: string }> = []
    const unsubscribe = onComposerInsertRequest(detail => inserts.push(detail))

    render(<Harness messages={[userMessage('user-1', 'first question')]} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Reply' }))

    await waitFor(() => expect(inserts).toHaveLength(1))
    expect(inserts[0]?.target).toBe('main')
    expect(expandComposerQuotes(inserts[0]!.text)).toBe('> first question')
    // The quote rides the draft, not a per-chat pending-reply slot.
    expect(replyTargetFor('chat-1')).toBeUndefined()

    unsubscribe()
  })

  it('keeps several quotes in one draft', async () => {
    const inserts: Array<{ target: string; text: string }> = []
    const unsubscribe = onComposerInsertRequest(detail => inserts.push(detail))

    render(<Harness messages={[userMessage('user-1', 'first question'), assistantMessage()]} />)

    for (const button of await screen.findAllByRole('button', { name: 'Reply' })) {
      fireEvent.click(button)
    }

    await waitFor(() => expect(inserts).toHaveLength(2))
    expect(inserts.map(insert => expandComposerQuotes(insert.text))).toEqual(['> first question', '> done'])

    unsubscribe()
  })

  it('draws Reply and Restore at one size, with arrows that do not look alike (#179083)', async () => {
    render(<Harness messages={[userMessage('user-1', 'first question'), assistantMessage()]} onRestoreToMessage={vi.fn()} />)

    const restore = await screen.findByRole('button', { name: 'Restore checkpoint' })
    const reply = within(restore.parentElement!).getByRole('button', { name: 'Reply' })
    const glyph = (button: HTMLElement) => button.querySelector<HTMLElement>('.codicon')!

    expect(reply.className).toBe(restore.className)
    expect(glyph(reply).style.fontSize).toBe(glyph(restore).style.fontSize)
    // `discard` is the other left-pointing arrow, in both icon sets.
    expect(glyph(restore).classList).not.toContain('codicon-discard')
  })

  it('renders the persisted quote header and pulses the target on click', async () => {
    const target = { ...userMessage('user-1', 'the earlier message'), metadata: { custom: { rowId: 7 } } } as ThreadMessage
    const reply = {
      ...userMessage('user-2', 'my answer'),
      metadata: {
        custom: {
          replyTo: { author: 'user', excerpt: 'the earlier message', messageId: 'user-1', rowId: 7 }
        }
      }
    } as ThreadMessage

    render(<Harness messages={[target, reply]} />)

    fireEvent.click(await screen.findByRole('button', { name: /Replying to You/u }))

    const original = window.document.querySelector('[data-reply-row-id="7"]')

    expect(original).toBeTruthy()
    expect(original?.hasAttribute('data-reply-highlight')).toBe(true)
    expect(Element.prototype.scrollIntoView).toHaveBeenCalled()
  })

  it('cancels the composer quote with ×, scoped to its own chat', async () => {
    setReplyTarget('chat-1', { author: 'assistant', excerpt: 'quoted reply', messageId: 'assistant-1' })
    setReplyTarget('chat-2', { author: 'user', excerpt: 'other chat', messageId: 'user-9' })

    render(<ComposerReplyBar sessionKey="chat-1" />)

    expect(screen.getByText(/Replying to Hermes/u)).toBeTruthy()

    fireEvent.click(await screen.findByRole('button', { name: 'Cancel reply' }))
    expect(replyTargetFor('chat-1')).toBeUndefined()
    expect(replyTargetFor('chat-2')).toMatchObject({ excerpt: 'other chat' })
  })

  it('offers Reply alongside the assistant actions', async () => {
    const inserts: Array<{ target: string; text: string }> = []
    const unsubscribe = onComposerInsertRequest(detail => inserts.push(detail))

    render(<Harness messages={[assistantMessage()]} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Reply' }))

    await waitFor(() => expect(inserts).toHaveLength(1))
    expect(expandComposerQuotes(inserts[0]!.text)).toBe('> done')

    unsubscribe()
  })

  it('marks only assistant prose as quotable, never reasoning or tool chrome', async () => {
    const message = {
      ...assistantMessage(),
      content: [
        { type: 'reasoning', text: 'checked carefully' },
        {
          args: { path: '/tmp/a' },
          argsText: '{"path":"/tmp/a"}',
          result: 'tool output',
          status: { type: 'complete' },
          toolCallId: 'call-1',
          toolName: 'read_file',
          type: 'tool-call'
        },
        { type: 'text', text: 'the answer' }
      ]
    } as ThreadMessage

    render(<Harness messages={[message]} />)

    const root = await waitFor(() => {
      const node = window.document.querySelector('[data-slot="aui_assistant-message-root"]')

      expect(node).toBeTruthy()

      return node!
    })

    // The quote marker rides the prose part only; the container wrapping the tool drawer,
    // reasoning block and notices carries none.
    expect(Array.from(root.querySelectorAll('[data-reply-content]'), node => node.textContent)).toEqual([
      'the answer'
    ])
    expect(
      root.querySelector('[data-slot="aui_assistant-message-content"]')?.hasAttribute('data-reply-content')
    ).toBe(false)
    // The chrome really rendered beside the prose, so the exclusion above is not vacuous.
    expect(root.textContent).toContain('Thought')
    expect(root.querySelector('[data-slot="tool-title"]')).not.toBeNull()
  })

  it('offers no Reply for an attachment-only user message', async () => {
    const message = {
      ...userMessage('user-empty', ''),
      metadata: { custom: { attachmentRefs: ['@file:/tmp/brief.pdf'] } }
    } as ThreadMessage

    render(<Harness messages={[message]} />)

    await waitFor(() =>
      expect(window.document.querySelector('[data-slot="aui_user-message-root"]')).toBeTruthy()
    )
    expect(screen.queryByRole('button', { name: 'Reply' })).toBeNull()
    expect(window.document.querySelector('[data-reply-message-id]')).toBeNull()
  })

  it('migrates a pending quote to the durable key and keeps an existing destination', () => {
    setReplyTarget('runtime-1', { author: 'user', excerpt: 'source quote', messageId: 'user-1' })
    expect(migrateReplyTarget('runtime-1', 'chat-1')).toBe(true)
    expect(replyTargetFor('runtime-1')).toBeUndefined()
    expect(replyTargetFor('chat-1')).toMatchObject({ excerpt: 'source quote' })

    setReplyTarget('runtime-2', { author: 'assistant', excerpt: 'losing quote', messageId: 'assistant-1' })
    setReplyTarget('chat-1', { author: 'user', excerpt: 'destination wins', messageId: 'user-2' })
    expect(migrateReplyTarget('runtime-2', 'chat-1')).toBe(true)
    expect(replyTargetFor('runtime-2')).toBeUndefined()
    expect(replyTargetFor('chat-1')).toMatchObject({ excerpt: 'destination wins' })

    expect(migrateReplyTarget('chat-1', 'chat-1')).toBe(false)
  })
})
