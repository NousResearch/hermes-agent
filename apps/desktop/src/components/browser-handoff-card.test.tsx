import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { stubResizeObserver } from '@/test/jsdom'

vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

import { PromptOverlays } from '@/components/prompt-overlays'
import { $gateway } from '@/store/gateway'
import { $profiles } from '@/store/profile'
import {
  clearAllPrompts,
  sessionAwaitingInput,
  sessionBrowserHandoffRequest,
  setBrowserHandoffRequest
} from '@/store/prompts'
import { hasOpenServerRequest, rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'

stubResizeObserver()

beforeEach(() => {
  resetServerRequestsForTests()
})

afterEach(() => {
  cleanup()
  clearAllPrompts()
  resetServerRequestsForTests()
  _resetSessionOwnerHintsForTests()
  $gateway.set(null)
  vi.clearAllMocks()
})

it('renders Computer Action needed card, transitions to live Take over sheet, then collapses to Done chip with sandbox=""', async () => {
  $profiles.set([{ name: 'owner' }] as never)
  setSessionOwnerHint('session-a', { connectionId: 'conn-1', profile: 'owner' })
  const respond = vi.fn()
  $activeSessionId.set('session-a')
  $gateway.set({ request: vi.fn() } as never)
  rememberServerRequest({ fail: vi.fn(), id: 'req-ho-1', method: 'browser.handoff', params: {}, respond })
  setBrowserHandoffRequest({
    handoffId: 'ho_abc123',
    mode: 'takeover',
    reason: 'Confirm GitHub access via authenticator, then tap I am done.',
    requestId: 'req-ho-1',
    securityNote: 'Signing in happens in the agent browser session.',
    sessionId: 'session-a',
    site: 'github.com',
    takeoverUrl: 'http://127.0.0.1:9120/api/browser-handoff/tok_test_123',
    timeoutS: 600
  })

  expect(sessionAwaitingInput('session-a').get()).toBe(true)

  const { baseElement } = render(<PromptOverlays sessionId="session-a" />)

  // State 1: "Computer — Action needed" card
  expect(baseElement.textContent).toContain('Computer')
  expect(baseElement.textContent).toContain('Action needed')
  expect(baseElement.textContent).toContain('github.com')

  // State 2: Click "Take over" -> embeds live takeover sheet iframe
  const takeOverBtn = Array.from(baseElement.querySelectorAll('button')).find(b => b.textContent?.includes('Take over'))
  expect(takeOverBtn).toBeTruthy()
  fireEvent.click(takeOverBtn!)

  const liveIframe = baseElement.querySelector('iframe') as HTMLIFrameElement
  expect(liveIframe).toBeTruthy()
  expect(liveIframe.getAttribute('src')).toBe('http://127.0.0.1:9120/api/browser-handoff/tok_test_123?embed=1')

  // State 3: Click "I'm done" -> responds { value: 'done' }, clears request, shows "Computer · Done · Open computer"
  const doneBtn = Array.from(baseElement.querySelectorAll('button')).find(b => b.textContent?.includes("I'm done"))
  expect(doneBtn).toBeTruthy()
  fireEvent.click(doneBtn!)

  await waitFor(() => expect(respond).toHaveBeenCalledTimes(1))
  expect(respond).toHaveBeenCalledWith({ value: 'done' })
  expect(hasOpenServerRequest('req-ho-1')).toBe(false)
  await waitFor(() => expect(sessionBrowserHandoffRequest('session-a').get()).toBeNull())
  expect(sessionAwaitingInput('session-a').get()).toBe(false)

  // Reopening "Open computer" renders a strictly sandboxed read-only iframe (`sandbox=""`).
  const reopenBtn = Array.from(baseElement.querySelectorAll('button')).find(b =>
    b.textContent?.includes('Open computer')
  )
  expect(reopenBtn).toBeTruthy()
  fireEvent.click(reopenBtn!)

  const doneIframe = baseElement.querySelector('iframe') as HTMLIFrameElement
  expect(doneIframe).toBeTruthy()
  expect(doneIframe.getAttribute('sandbox')).toBe('')
})

it('clearAllPrompts clears parked browser handoff requests cleanly', () => {
  setBrowserHandoffRequest({
    handoffId: 'ho_clear',
    mode: 'secret',
    reason: 'Enter password',
    requestId: 'req-ho-2',
    securityNote: '',
    sessionId: 'session-x',
    site: 'example.com',
    takeoverUrl: 'http://127.0.0.1:9120/api/browser-handoff/tok_clear',
    timeoutS: 300
  })
  expect(sessionBrowserHandoffRequest('session-x').get()).not.toBeNull()
  clearAllPrompts('session-x')
  expect(sessionBrowserHandoffRequest('session-x').get()).toBeNull()
})
