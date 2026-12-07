import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { sessionRoute } from '@/app/routes'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { $sessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { resolveBranchForkIndex } from './fork-marker'
import { buildGroups } from './list'
import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

function makeUserMsg(id: string, text: string, timestampSec: number): ThreadMessage {
  return {
    attachments: [],
    content: [{ text, type: 'text' }],
    createdAt: new Date(timestampSec * 1000),
    id,
    metadata: { custom: { timelineTimestamp: timestampSec } },
    role: 'user'
  } as ThreadMessage
}

function makeAssistantMsg(id: string, text: string, timestampSec: number): ThreadMessage {
  return {
    content: [{ text, type: 'text' }],
    createdAt: new Date(timestampSec * 1000),
    id,
    metadata: {
      custom: { timelineTimestamp: timestampSec },
      steps: [],
      unstable_annotations: [],
      unstable_data: [],
      unstable_state: null
    },
    role: 'assistant',
    status: { reason: 'stop', type: 'complete' }
  } as ThreadMessage
}

function LocationProbe() {
  const location = useLocation()

  return <output data-testid="route-path">{location.pathname}</output>
}

function ThreadHarness({ messages, sessionId }: { messages: ThreadMessage[]; sessionId: string }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning: false,
    messages,
    onNew: async () => {}
  })

  return (
    <MemoryRouter initialEntries={[sessionRoute(sessionId)]}>
      <StableNavigateProvider>
        <AssistantRuntimeProvider runtime={runtime}>
          <TranscriptWindowProvider value={{ expandWindow: () => {}, olderAvailable: false }}>
            <LocationProbe />
            <Thread sessionId={sessionId} sessionKey={sessionId} />
          </TranscriptWindowProvider>
        </AssistantRuntimeProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

beforeEach(() => {
  $shellChoice.set(true)
  $sessions.set([])
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $sessions.set([])
})

describe('resolveBranchForkIndex', () => {
  const groups = buildGroups('0:u1:user:1\n1:a1:assistant:1\n2:u2:user:1\n3:a2:assistant:1')

  it('places the fork boundary using forkMessageCount when present', () => {
    expect(resolveBranchForkIndex(groups, [], { forkMessageCount: 2, startedAt: 200 })).toBe(1)
    expect(resolveBranchForkIndex(groups, [], { forkMessageCount: 4, startedAt: 200 })).toBe(2)
    expect(resolveBranchForkIndex(groups, [], { forkMessageCount: 0, startedAt: 200 })).toBe(0)
  })

  it('places the fork boundary using message timestamps against branch startedAt', () => {
    expect(resolveBranchForkIndex(groups, [100, 110, 210, 220], { forkMessageCount: null, startedAt: 200 })).toBe(1)
    // All messages inherited -> sits after the last inherited assistant message.
    expect(resolveBranchForkIndex(groups, [100, 110, 150, 160], { forkMessageCount: null, startedAt: 200 })).toBe(2)
    // No inherited messages loaded -> falls back cleanly to top of branch.
    expect(resolveBranchForkIndex(groups, [210, 220, 250, 260], { forkMessageCount: null, startedAt: 200 })).toBe(0)
    expect(resolveBranchForkIndex([], [], { forkMessageCount: null, startedAt: 200 })).toBe(0)
  })
})

describe('BranchForkMarker inside Portal ThreadMessageList (HADESK-472)', () => {
  it('renders exactly one fork marker at the exact boundary and opens the parent chat on click', async () => {
    const parent = makeSessionInfo({
      id: 'parent-chat',
      started_at: 100,
      title: 'Auth refactor'
    })
    const branch = makeSessionInfo({
      _branched_from: 'parent-chat',
      id: 'branch-chat',
      parent_session_id: 'parent-chat',
      started_at: 200,
      title: 'Try passkeys'
    })
    $sessions.set([parent, branch])

    const messages = [
      makeUserMsg('u1', 'Inherited prompt', 100),
      makeAssistantMsg('a1', 'Inherited reply', 110),
      makeUserMsg('u2', 'Branch first prompt', 210),
      makeAssistantMsg('a2', 'Branch reply', 220)
    ]

    const { container } = render(<ThreadHarness messages={messages} sessionId="branch-chat" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    const markers = container.querySelectorAll('[data-slot="branch-fork-marker"]')

    expect(markers).toHaveLength(1)
    expect(markers[0].querySelectorAll('.portal-branch-fork-rule')).toHaveLength(2)
    expect(markers[0].textContent).toContain('Branched from Auth refactor')

    // Confirm exact DOM order: inherited turn -> fork marker -> branch turn.
    const contentChildren = [...container.querySelector('[data-slot="aui_thread-content"]')!.children]
    const slots = contentChildren
      .map(el => el.getAttribute('data-slot'))
      .filter(slot => slot === 'aui_message-group' || slot === 'branch-fork-marker')

    expect(slots).toEqual(['aui_message-group', 'branch-fork-marker', 'aui_message-group'])

    const parentButton = screen.getByRole('button', { name: 'Open parent chat: Auth refactor' })

    fireEvent.click(parentButton)
    expect(screen.getByTestId('route-path').textContent).toBe(sessionRoute('parent-chat'))
  })

  it('falls back cleanly to top of branch when no inherited messages are loaded yet', async () => {
    const parent = makeSessionInfo({ id: 'parent-chat', started_at: 100, title: 'API plan' })
    const branch = makeSessionInfo({
      _branched_from: 'parent-chat',
      id: 'branch-chat',
      parent_session_id: 'parent-chat',
      started_at: 200,
      title: 'GraphQL branch'
    })
    $sessions.set([parent, branch])

    const messages = [
      makeUserMsg('u1', 'First branch message only', 210),
      makeAssistantMsg('a1', 'Branch answer', 220)
    ]

    const { container } = render(<ThreadHarness messages={messages} sessionId="branch-chat" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    const contentChildren = [...container.querySelector('[data-slot="aui_thread-content"]')!.children]
    const slots = contentChildren
      .map(el => el.getAttribute('data-slot'))
      .filter(slot => slot === 'aui_message-group' || slot === 'branch-fork-marker')

    expect(slots).toEqual(['branch-fork-marker', 'aui_message-group'])
  })

  it('leaves Classic shell and non-branched Portal conversations untouched', async () => {
    const parent = makeSessionInfo({ id: 'parent-chat', started_at: 100, title: 'Auth refactor' })
    const branch = makeSessionInfo({
      _branched_from: 'parent-chat',
      id: 'branch-chat',
      parent_session_id: 'parent-chat',
      started_at: 200,
      title: 'Try passkeys'
    })
    $sessions.set([parent, branch])

    const messages = [
      makeUserMsg('u1', 'Inherited prompt', 100),
      makeAssistantMsg('a1', 'Inherited reply', 110),
      makeUserMsg('u2', 'Branch first prompt', 210)
    ]

    // Classic shell: zero fork markers.
    $shellChoice.set(false)
    const classic = render(<ThreadHarness messages={messages} sessionId="branch-chat" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })
    expect(classic.container.querySelector('[data-slot="branch-fork-marker"]')).toBeNull()
    classic.unmount()

    // Non-branched Portal chat: zero fork markers.
    $shellChoice.set(true)
    const root = render(<ThreadHarness messages={messages} sessionId="parent-chat" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })
    expect(root.container.querySelector('[data-slot="branch-fork-marker"]')).toBeNull()
  })
})
