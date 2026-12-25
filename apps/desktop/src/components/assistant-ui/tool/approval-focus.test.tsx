import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { registerFloatingComposer } from '@/app/chat/composer/floating-target'
import { cancelApprovalFocus, requestApprovalFocus } from '@/store/approval-focus'
import { clearAllPrompts, clearApprovalRequest, sessionApprovalRequests, setApprovalRequest } from '@/store/prompts'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { PendingApprovalStack } from './approval'

function Chat() {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages: [], isRunning: false, onNew: async () => {} })

  return (
    <div data-chat-surface="" data-composer-surface-id="approval-test">
      <div data-composer-owner="approval-test">
        <div data-slot="composer-rich-input" tabIndex={-1} />
      </div>
      <AssistantRuntimeProvider runtime={runtime}>
        <PendingApprovalStack />
      </AssistantRuntimeProvider>
    </div>
  )
}

let unregisterComposer: (() => void) | undefined

beforeAll(() => {
  stubMenuDomApis()
  stubResizeObserver()
})

afterEach(() => {
  unregisterComposer?.()
  unregisterComposer = undefined
  cleanup()
  cancelApprovalFocus()
  clearAllPrompts()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  vi.restoreAllMocks()
})

function pending(requestId: string, sessionId = 'runtime') {
  setApprovalRequest({ command: requestId, description: '', requestId, sessionId })
}

function focusHint(requestId: string) {
  requestApprovalFocus('stored', { focus: 'approval', requestId }, () => true)
}

it('reveals and focuses only the exact pending card, including a non-front card replayed after opening', async () => {
  $activeSessionId.set('runtime')
  $selectedStoredSessionId.set('stored')
  pending('first')
  pending('target', 'another-runtime')
  const scroll = vi.spyOn(HTMLElement.prototype, 'scrollIntoView').mockImplementation(() => {})
  vi.spyOn(HTMLElement.prototype, 'getClientRects').mockReturnValue([{}] as unknown as DOMRectList)
  const { container } = render(<Chat />)
  const doc = container.ownerDocument
  unregisterComposer = registerFloatingComposer('approval-test', { groupId: 'approval-test', target: 'main' })

  act(() => focusHint('target'))
  expect(doc.activeElement?.getAttribute('data-request-id')).not.toBe('first')
  expect(scroll).not.toHaveBeenCalled()

  act(() => pending('target'))
  await waitFor(() => expect(doc.activeElement?.getAttribute('data-request-id')).toBe('target'))
  expect(scroll).toHaveBeenCalledWith({ block: 'nearest', behavior: 'instant' })
  expect(
    sessionApprovalRequests('runtime')
      .get()
      .map(request => request.requestId)
  ).toEqual(['first', 'target'])
  // Consuming the transient hint must not return the stack to the first card.
  expect(container.querySelector('[data-stack-active="true"] [data-request-id]')?.getAttribute('data-request-id')).toBe(
    'target'
  )
})

it('does not focus another card for settled/missing requests, or steal focus after newer user intent', async () => {
  $activeSessionId.set('runtime')
  $selectedStoredSessionId.set('stored')
  pending('first')
  pending('settled')
  clearApprovalRequest('runtime', 'settled')
  const scroll = vi.spyOn(HTMLElement.prototype, 'scrollIntoView').mockImplementation(() => {})
  vi.spyOn(HTMLElement.prototype, 'getClientRects').mockReturnValue([{}] as unknown as DOMRectList)
  const { container } = render(<Chat />)
  const doc = container.ownerDocument
  const input = doc.createElement('input')
  doc.body.append(input)
  input.focus()

  try {
    act(() => focusHint('settled'))
    await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
    expect(doc.activeElement).toBe(input)
    expect(scroll).not.toHaveBeenCalled()

    act(() => {
      focusHint('late')
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' }))
      pending('late')
    })
    await act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))
    expect(doc.activeElement).toBe(input)
    expect(scroll).not.toHaveBeenCalled()
  } finally {
    input.remove()
  }
})
