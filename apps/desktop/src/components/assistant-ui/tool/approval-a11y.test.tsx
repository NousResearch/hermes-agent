// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { registerFloatingComposer } from '@/app/chat/composer/floating-target'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { registry } from '@/contrib'
import type { HermesGateway } from '@/hermes'
import { CHAT_HEADER_IDENTITY_AREA } from '@/lib/chat-header-identity'
import { handleApprovalKey, releaseApprovalKey } from '@/lib/keybinds/approval-keys'
import { $gateway } from '@/store/gateway'
import { approvalKindFields, clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { PendingApprovalStack } from './approval'

function Runtime({ children }: { children: ReactNode }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages: [], isRunning: false, onNew: async () => {} })

  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>
}

const composer = (chat: string) => (
  <div data-composer-owner={chat}>
    <div aria-label={`Message ${chat}`} contentEditable data-slot="composer-rich-input" role="textbox" tabIndex={0} />
  </div>
)

/** The chat's composer is popped out: it sits outside the chat, beside another chat's. */
const chatView = (visible = true) => (
  <Runtime>
    {composer('other')}
    <section data-chat-surface="" data-composer-surface-id="mine" data-composer-target="main">
      <PaneVisibleContext value={visible}>
        <PendingApprovalStack />
      </PaneVisibleContext>
    </section>
    {composer('mine')}
  </Runtime>
)

const renderChat = () => render(chatView())

const ask = (requestId: string, command: string) =>
  setApprovalRequest({ command, description: command, requestId, sessionId: 'sess-1' })

function describedBy(element: HTMLElement) {
  const ids = (element.getAttribute('aria-describedby') ?? '').split(' ')

  return ids.map(id => element.ownerDocument.getElementById(id)?.textContent ?? '').join(' ')
}

beforeAll(() => {
  stubMenuDomApis()
  stubResizeObserver()
})

afterEach(() => {
  cleanup()
  releaseApprovalKey()
  clearAllPrompts()
  resetServerRequestsForTests()
  $activeSessionId.set(null)
  $gateway.set(null)
})

describe('approval cards without a pointer', () => {
  it('names the bot that owns the chat, what it asks for and how long the answer lasts', () => {
    const dispose = registry.register({
      area: CHAT_HEADER_IDENTITY_AREA,
      data: { resolve: () => ({ title: 'Ada' }) },
      id: 'test:approval-requester'
    })

    $activeSessionId.set('sess-1')
    ask('a1', 'rm -rf build')
    const command = renderChat()
    const card = screen.getByRole('group', { name: 'Ada asks to run a command' })
    expect(describedBy(card)).toMatch(/rm -rf build.*Run allows it this time only/)
    expect(screen.getByRole('button', { name: 'Run' })).toBeTruthy()
    command.unmount()

    clearAllPrompts()
    setApprovalRequest({
      command: '',
      description: '',
      requestId: 'f1',
      sessionId: 'sess-1',
      ...approvalKindFields({ access: 'read_write', kind: 'access', path: '/srv/data' })
    })
    renderChat()
    expect(describedBy(screen.getByRole('group', { name: 'Ada asks for folder access' }))).toMatch(
      /\/srv\/data.*Read and write.*Until the sandbox is switched off/
    )
    dispose()
  })

  it('speaks each request that arrives together and each answer once, and keeps the keyboard in the chat', async () => {
    $gateway.set({ request: vi.fn().mockResolvedValue({ resolved: true }) } as unknown as HermesGateway)
    $activeSessionId.set('sess-1')
    // The app hands focus to this chat's message box on most moves it did not see the keyboard make.
    const unregister = registerFloatingComposer('mine', { groupId: 'zone', target: 'main' })

    // Every line put into a live region, repeats included: a screen reader reads each one.
    const spoken: string[] = []

    const note = (records: MutationRecord[]) => {
      for (const { addedNodes, target } of records) {
        if ((target as Element).closest('[aria-live]')) {
          spoken.push(...Array.from(addedNodes, node => node.textContent ?? ''))
        }
      }
    }

    const observer = new MutationObserver(note)
    const first = render(chatView(false))
    observer.observe(first.baseElement, { characterData: true, childList: true, subtree: true })

    act(() => {
      ask('k1', 'one')
      ask('k2', 'two')
    })
    // Nothing in a background tab is read out, so its lines wait until the tab is shown.
    note(observer.takeRecords())
    expect(spoken).toEqual([])
    first.rerender(chatView())
    await waitFor(() => expect(spoken).toHaveLength(2))
    expect(spoken).toEqual([
      'Approval needed: Hermes asks to run a command · 1 of 2',
      'Approval needed: Hermes asks to run a command · 2 of 2'
    ])

    // Leaving the chat and coming back is not a new request.
    first.unmount()
    renderChat()

    const reject = async (name: RegExp) => {
      const card = await screen.findByRole('group', { name })
      const button = card.querySelector<HTMLElement>('[data-approval-deny]')!
      fireEvent.keyDown(card, { key: 'Tab' })
      button.focus()
      fireEvent.keyDown(button, { key: 'Enter' })
      fireEvent.click(button)

      return card.ownerDocument
    }

    const page = await reject(/1 of 2/)
    await waitFor(() => expect(page.activeElement).toBe(screen.getByRole('group', { name: /2 of 2/ })))
    await reject(/2 of 2/)
    await waitFor(() => expect(page.activeElement).toBe(screen.getByRole('textbox', { name: 'Message mine' })))

    note(observer.takeRecords())
    observer.disconnect()
    unregister()
    expect(spoken.slice(2)).toEqual(['Rejected: one', 'Rejected: two'])
  })
  it('answers the card the key was pressed on, not the chat that holds the message box', () => {
    const chat = (id: string) => (
      <section data-chat-surface="" data-composer-surface-id={id} data-composer-target={id}>
        <div data-approval-stack="">
          <article data-stack-active="true" data-testid={`card ${id}`} tabIndex={-1}>
            <button data-approval-deny="" onClick={() => answers.push(`deny ${id}`)} />
            <button data-approval-run="" onClick={() => answers.push(`run ${id}`)} />
          </article>
        </div>
      </section>
    )

    const answers: string[] = []
    // Voice input can pin the message box to one chat while the keyboard is on the other chat's card.
    const unregister = registerFloatingComposer('tile:a', { groupId: 'zone', target: 'tile:a' })
    render([chat('tile:a'), chat('tile:b')])

    const press = (key: string) => {
      const card = screen.getByTestId('card tile:b')
      const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key })
      card.addEventListener('keydown', handleApprovalKey, { once: true })
      card.dispatchEvent(event)

      return event.defaultPrevented
    }

    expect([press('Enter'), press('Escape')]).toEqual([true, true])
    expect(answers).toEqual(['run tile:b', 'deny tile:b'])
    unregister()
  })
})
