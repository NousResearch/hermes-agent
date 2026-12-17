// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render as renderUi, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { releaseApprovalKey } from '@/lib/keybinds/approval-keys'
import { $gateway } from '@/store/gateway'
import { approvalKindFields, clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { PendingApprovalStack } from './approval'

// What a screen reader user meets on an approval card with no pointer: each
// card is a named group that says what is asked, for which thing and for how
// long; each answer is announced once in one live region; focus never falls
// to <body> after a keyboard answer.

function Runtime({ children }: { children: ReactNode }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages: [], isRunning: false, onNew: async () => {} })

  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>
}

function renderStack() {
  return renderUi(
    <Runtime>
      <div data-composer-target="main">
        <PendingApprovalStack />
        <div aria-label="Message" contentEditable data-slot="composer-rich-input" role="textbox" tabIndex={0} />
      </div>
    </Runtime>
  )
}

// The jsdom document every render lands in (screen queries cannot see focus or ARIA id references).
const page = () => screen.getByRole('textbox', { name: 'Message' }).ownerDocument

const liveRegion = () => page().querySelector<HTMLElement>('[data-slot="tool-approval-announcer"]')

const describedBy = (element: HTMLElement) =>
  (element.getAttribute('aria-describedby') ?? '')
    .split(' ')
    .map(id => page().getElementById(id)?.textContent ?? '')
    .join(' ')

const politeRegions = () => page().querySelectorAll('[aria-live]:not([aria-live="off"])').length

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

function mockGateway() {
  const request = vi.fn().mockResolvedValue({ resolved: true })
  $gateway.set({ request } as unknown as HermesGateway)

  return request
}

describe('approval cards without a pointer', () => {
  it('names a command card, its command and each answer without glyphs', () => {
    $activeSessionId.set('sess-1')
    setApprovalRequest({ command: 'rm -rf build', description: 'recursive delete', requestId: 'a1', sessionId: 'sess-1' })
    setApprovalRequest({ command: 'git push', description: 'push', requestId: 'a2', sessionId: 'sess-1' })
    renderStack()

    const card = screen.getByRole('group', { name: 'Hermes asks to run a command · 1 of 2' })
    const description = describedBy(card)
    expect(description).toContain('rm -rf build')
    expect(description).toContain('Run allows it this time only')
    expect(screen.getByRole('button', { name: 'Run' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Reject' })).toBeTruthy()
  })

  it('reads a folder card’s folder, access level and how long Allow lasts', () => {
    $activeSessionId.set('sess-1')
    setApprovalRequest({
      command: '',
      description: '',
      requestId: 'f1',
      sessionId: 'sess-1',
      ...approvalKindFields({ access: 'read_write', kind: 'access', path: '/srv/data' })
    })
    renderStack()

    const card = screen.getByRole('group', { name: 'Hermes asks for folder access' })
    const description = describedBy(card)
    expect(description).toContain('/srv/data')
    expect(description).toContain('Read and write')
    expect(description).toContain('Until the sandbox is switched off')
  })

  it('announces a new card once and the deny outcome once, then hands focus to the conversation', async () => {
    mockGateway()
    $activeSessionId.set('sess-1')
    renderStack()

    act(() => {
      setApprovalRequest({ command: 'rm -rf build', description: 'delete', requestId: 'k1', sessionId: 'sess-1' })
    })
    await waitFor(() => expect(liveRegion()?.textContent).toBe('Approval needed: Hermes asks to run a command'))
    expect(politeRegions()).toBe(1)

    const reject = screen.getByRole('button', { name: 'Reject' })
    reject.focus()
    fireEvent.click(reject)

    await waitFor(() => expect(liveRegion()?.textContent).toBe('Rejected: rm -rf build'))
    await waitFor(() => expect(page().activeElement?.getAttribute('data-slot')).toBe('composer-rich-input'))
    // Exactly once: the region holds the outcome, nothing else in the card announces.
    expect(screen.queryByRole('group')).toBeNull()
    expect(politeRegions()).toBe(1)
  })

  it('moves keyboard focus to the next card’s answer when another approval waits', async () => {
    mockGateway()
    $activeSessionId.set('sess-1')
    setApprovalRequest({ command: 'one', description: 'one', requestId: 'n1', sessionId: 'sess-1' })
    setApprovalRequest({ command: 'two', description: 'two', requestId: 'n2', sessionId: 'sess-1' })
    renderStack()

    const reject = screen.getByRole('button', { name: 'Reject' })
    reject.focus()
    fireEvent.click(reject)

    await waitFor(() => expect(screen.getByRole('group', { name: /2 of 2/ })).toBeTruthy())
    await waitFor(() =>
      expect(screen.getByRole('group', { name: /2 of 2/ }).contains(page().activeElement)).toBe(true)
    )
  })
})
