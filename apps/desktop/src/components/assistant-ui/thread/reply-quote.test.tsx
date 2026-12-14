// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { markActiveComposer } from '@/app/chat/composer/focus'
import { ComposerReplyBar } from '@/app/chat/composer/reply-bar'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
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

function Harness({ messages }: { messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages,
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <ComposerScopeProvider value={SCOPE}>
      <AssistantRuntimeProvider runtime={runtime}>
        <Thread sessionKey="chat-1" />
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
  it('sets a per-chat pending reply from a user message action', async () => {
    render(<Harness messages={[userMessage('user-1', 'first question')]} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Reply' }))

    await waitFor(() =>
      expect(replyTargetFor('chat-1')).toMatchObject({ author: 'user', excerpt: 'first question', messageId: 'user-1' })
    )
    expect(replyTargetFor('chat-2')).toBeUndefined()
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

  it('cancels the composer quote with Esc and ×, scoped to its own chat', async () => {
    setReplyTarget('chat-1', { author: 'assistant', excerpt: 'quoted reply', messageId: 'assistant-1' })
    setReplyTarget('chat-2', { author: 'user', excerpt: 'other chat', messageId: 'user-9' })

    render(<ComposerReplyBar sessionKey="chat-1" />)

    expect(screen.getByText(/Replying to Hermes/u)).toBeTruthy()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(replyTargetFor('chat-1')).toBeUndefined()
    expect(replyTargetFor('chat-2')).toMatchObject({ excerpt: 'other chat' })

    setReplyTarget('chat-1', { author: 'user', excerpt: 'cancel me', messageId: 'user-1' })

    fireEvent.click(await screen.findByRole('button', { name: 'Cancel reply' }))
    expect(replyTargetFor('chat-1')).toBeUndefined()
  })

  it('offers Reply alongside the assistant actions', async () => {
    render(<Harness messages={[assistantMessage()]} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Reply' }))

    await waitFor(() => expect(replyTargetFor('chat-1')).toMatchObject({ author: 'assistant' }))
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

  it('only the active composer cancels its quote on Esc', () => {
    setReplyTarget('chat-1', { author: 'user', excerpt: 'main quote', messageId: 'user-1' })
    setReplyTarget('chat-2', { author: 'user', excerpt: 'tile quote', messageId: 'user-2' })

    render(
      <>
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, sessionKey: 'chat-1' }}>
          <ComposerReplyBar sessionKey="chat-1" />
        </ComposerScopeProvider>
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, sessionKey: 'chat-2', target: 'tile:a' }}>
          <ComposerReplyBar sessionKey="chat-2" />
        </ComposerScopeProvider>
      </>
    )

    markActiveComposer('tile:a')
    fireEvent.keyDown(window, { key: 'Escape' })

    expect(replyTargetFor('chat-2')).toBeUndefined()
    expect(replyTargetFor('chat-1')).toMatchObject({ excerpt: 'main quote' })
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
