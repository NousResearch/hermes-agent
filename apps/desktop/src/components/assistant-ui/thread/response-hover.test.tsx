import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, ThreadRuntime } from '../test-utils'

import { Thread } from '.'

beforeEach(stubThreadEnvironment)
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const stored = [
  { role: 'user', content: 'Check the build.', timestamp: 1 },
  { role: 'assistant', content: 'Step one looks fine.', timestamp: 2 },
  { role: 'assistant', content: 'Step two looks fine too.', timestamp: 3 }
] as SessionMessage[]

function renderResponse() {
  const view = render(
    <ThreadRuntime messages={toChatMessages(stored).map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )

  const group = view.container.querySelector<HTMLElement>('[data-slot="aui_response-group"]')!
  const footer = view.container.querySelector<HTMLElement>('[data-slot="aui_msg-footer"]')!

  return { ...view, footer, group }
}

it('shows the reply actions while the pointer is anywhere over the response, from the footer alone', async () => {
  const { container, footer, group } = renderResponse()

  await waitFor(() => expect(container.querySelector('[data-slot="aui_msg-actions"]')).not.toBeNull())
  const actions = container.querySelector<HTMLElement>('[data-slot="aui_msg-actions"]')!
  expect(footer.contains(actions)).toBe(true)
  expect(footer.hasAttribute('data-response-hover')).toBe(false)

  // Over the first reply of the response, far from the footer: the footer's actions reveal.
  const firstReply = group.querySelector<HTMLElement>('[data-slot="aui_assistant-message-root"]')!
  fireEvent.pointerEnter(group, { pointerType: 'mouse' })
  expect(firstReply.contains(footer)).toBe(false)
  expect(footer.hasAttribute('data-response-hover')).toBe(true)
  expect(actions.className).toContain('in-data-response-hover:opacity-100')
  expect(actions.className).toContain('in-data-response-hover:pointer-events-auto')

  fireEvent.pointerLeave(group, { pointerType: 'mouse' })
  expect(footer.hasAttribute('data-response-hover')).toBe(false)
})

it('keeps a tapped response revealed until the next press outside it, like touch hover', () => {
  const { footer, group } = renderResponse()

  fireEvent.pointerEnter(group, { pointerType: 'touch' })
  fireEvent.pointerLeave(group, { pointerType: 'touch' })
  expect(footer.hasAttribute('data-response-hover')).toBe(true)

  fireEvent.pointerDown(group.querySelector('[data-slot="aui_assistant-message-root"]')!, { pointerType: 'touch' })
  expect(footer.hasAttribute('data-response-hover')).toBe(true)

  fireEvent.pointerDown(group.ownerDocument.body, { pointerType: 'touch' })
  expect(footer.hasAttribute('data-response-hover')).toBe(false)
})

it('puts no hover group on the turn containers, so entering a long turn cannot restyle all of it', () => {
  const { container, group } = renderResponse()

  // Any `.group` here matches the app's `:is(:where(.group):hover *)` utilities, and Blink then
  // restyles the element's entire subtree on every hover change: the whole live turn.
  expect(group.classList.contains('group')).toBe(false)

  for (const root of container.querySelectorAll('[data-slot="aui_assistant-message-root"]')) {
    expect(root.classList.contains('group')).toBe(false)
  }
})
