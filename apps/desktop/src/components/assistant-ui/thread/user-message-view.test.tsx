import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { registry } from '@/contrib/registry'
import { USER_MESSAGE_AREA, type UserMessageContribution } from '@/lib/user-message-view'
import { $replyTargets, replyTargetFor } from '@/store/reply-target'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const FULL_TEXT = '> an answer\n\nmy own words'
const SCOPE = { ...MAIN_COMPOSER_SCOPE, sessionKey: 'chat-1' }

const resolveQuote: UserMessageContribution['resolve'] = ({ text }) => {
  const [quote, rest] = text.split('\n\n')

  return quote.startsWith('> ') ? { below: <button type="button">{quote.slice(2)}</button>, text: rest } : null
}

function Boom(): never {
  throw new Error('boom')
}

let dispose = () => {}

const claimWith = (resolve: unknown) => {
  dispose = registry.register({ area: USER_MESSAGE_AREA, data: { resolve }, id: 'quotes' })
}

function Harness({ text }: { text: string }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [userMessage('user-1', text), assistantMessage()],
    onEdit: async () => {},
    onNew: async () => {}
  })

  return (
    <ComposerScopeProvider value={SCOPE}>
      <AssistantRuntimeProvider runtime={runtime}>
        <Thread />
      </AssistantRuntimeProvider>
    </ComposerScopeProvider>
  )
}

const bubble = () => window.document.querySelector('[data-slot="aui_user-message-text"]')

afterEach(() => {
  cleanup()
  dispose()
  vi.restoreAllMocks()
  $replyTargets.set({})
})

describe('a contributed user message view', () => {
  it('shows the claimed part below the bubble, while edit keeps the full text and Reply the shown text', async () => {
    claimWith(resolveQuote)
    render(<Harness text={FULL_TEXT} />)

    const quote = await screen.findByRole('button', { name: 'an answer' })
    const message = bubble()!.closest<HTMLElement>('[data-slot="aui_user-message-root"]')!

    expect(bubble()!.textContent).toBe('my own words')
    // Outside the sticky bubble: not clamped with it and not nested in its edit button.
    expect(message.contains(quote)).toBe(false)

    fireEvent.click(within(message).getByRole('button', { name: 'Reply' }))
    expect(replyTargetFor('chat-1')?.excerpt).toBe('my own words')

    fireEvent.click(within(message).getByRole('button', { name: 'Edit message' }))
    expect((await screen.findByRole('textbox', { name: 'Edit message' })).textContent).toContain('an answer')
  })

  it('follows the plugin as it loads and unloads', async () => {
    render(<Harness text={FULL_TEXT} />)
    await waitFor(() => expect(bubble()?.textContent).toBe(FULL_TEXT))

    act(() => claimWith(resolveQuote))
    expect(bubble()?.textContent).toBe('my own words')

    act(() => dispose())
    expect(bubble()?.textContent).toBe(FULL_TEXT)
  })

  it.each([
    ['declines', () => null],
    ['throws', Boom],
    ['leaves the bubble blank', () => ({ below: 'x', text: ' ' })],
    ['returns a part that throws', () => ({ below: <Boom />, text: 'rest' })]
  ])('shows the full text when the plugin %s', async (_, resolve) => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    claimWith(resolve)
    render(<Harness text={FULL_TEXT} />)

    await waitFor(() => expect(bubble()?.textContent).toBe(FULL_TEXT))
    expect(window.document.querySelector('[data-slot="aui_user-message-below"]')).toBeNull()
  })
})
