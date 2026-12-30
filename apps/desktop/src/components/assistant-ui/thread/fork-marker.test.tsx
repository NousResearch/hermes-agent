import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { sessionRoute } from '@/app/routes'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { $chatLock, DEFAULT_CHAT_LOCK_SETTINGS, resetChatLockForTests } from '@/store/chat-lock'
import { $sessionResumeRequest, $sessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { resolveBranchForkIndex } from './fork-marker'
import { buildGroups } from './list'
import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

function makeUserMsg(id: string, text: string, timestampSec: number, rowId?: number): ThreadMessage {
  return {
    attachments: [],
    content: [{ text, type: 'text' }],
    createdAt: new Date(timestampSec * 1000),
    id,
    metadata: { custom: { ...(rowId !== undefined ? { rowId } : {}), timelineTimestamp: timestampSec } },
    role: 'user'
  } as ThreadMessage
}

function makeAssistantMsg(id: string, text: string, timestampSec: number, rowId?: number): ThreadMessage {
  return {
    content: [{ text, type: 'text' }],
    createdAt: new Date(timestampSec * 1000),
    id,
    metadata: {
      custom: { ...(rowId !== undefined ? { rowId } : {}), timelineTimestamp: timestampSec },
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

function ThreadHarness({
  messages,
  olderAvailable = false,
  sessionId
}: {
  messages: ThreadMessage[]
  olderAvailable?: boolean
  sessionId: string
}) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning: false,
    messages,
    onNew: async () => {}
  })

  return (
    <MemoryRouter initialEntries={[sessionRoute(sessionId)]}>
      <StableNavigateProvider>
        <AssistantRuntimeProvider runtime={runtime}>
          <TranscriptWindowProvider value={{ expandWindow: () => {}, olderAvailable }}>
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
  $sessionResumeRequest.set(null)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $sessions.set([])
  $sessionResumeRequest.set(null)
})

describe('resolveBranchForkIndex', () => {
  const groups = buildGroups('0:u1:user:1\n1:a1:assistant:1\n2:u2:user:1\n3:a2:assistant:1')

  it('anchors first to durable forkAfterRowId so folded tool rows never overshoot the boundary', () => {
    // Parent had 5 DB rows (rows 10..14 including folded role='tool' rows) projected into 2 ThreadMessages.
    expect(
      resolveBranchForkIndex(
        groups,
        [300, 301, 302, 303],
        { forkAfterRowId: 14, forkMessageCount: 5, startedAt: 299 },
        [10, 14, 15, 16]
      )
    ).toBe(1)
  })

  it('places the fork boundary using forkMessageCount when durable row ids are absent', () => {
    expect(resolveBranchForkIndex(groups, [], { forkAfterRowId: null, forkMessageCount: 2, startedAt: 200 })).toBe(1)
    expect(resolveBranchForkIndex(groups, [], { forkAfterRowId: null, forkMessageCount: 4, startedAt: 200 })).toBe(2)
    expect(resolveBranchForkIndex(groups, [], { forkAfterRowId: null, forkMessageCount: 0, startedAt: 200 })).toBe(0)
  })

  it('places the fork boundary using message timestamps against branch startedAt for legacy branches', () => {
    expect(
      resolveBranchForkIndex(groups, [100, 110, 210, 220], { forkAfterRowId: null, forkMessageCount: null, startedAt: 200 })
    ).toBe(1)
    // All messages inherited -> sits after the last inherited assistant message.
    expect(
      resolveBranchForkIndex(groups, [100, 110, 150, 160], { forkAfterRowId: null, forkMessageCount: null, startedAt: 200 })
    ).toBe(2)
    // No inherited messages loaded -> falls back cleanly to top of branch.
    expect(
      resolveBranchForkIndex(groups, [210, 220, 250, 260], { forkAfterRowId: null, forkMessageCount: null, startedAt: 200 })
    ).toBe(0)
    expect(resolveBranchForkIndex([], [], { forkAfterRowId: null, forkMessageCount: null, startedAt: 200 })).toBe(0)
  })

  it('never splices between consecutive standalone assistant/tool-call groups or on synthetic unpersisted rows inside inherited history', () => {
    const standaloneThenTurn = buildGroups('0:t1:assistant:1\n1:s1:system:1\n2:t2:assistant:1\n3:u1:user:1\n4:a1:assistant:1')

    // Synthetic system notice at index 1 (rowId undefined) between inherited rows 10 and 12 must NOT hijack the divider.
    expect(
      resolveBranchForkIndex(
        standaloneThenTurn,
        [100, 105, 110, 210, 220],
        { forkAfterRowId: 12, forkMessageCount: null, startedAt: 200 },
        [10, undefined, 12, 13, 14]
      )
    ).toBe(3)

    // Even if forkAfterRowId sits mid-run between standalone tool calls (10 <= 11 < 12), snap past the run to the next turn.
    expect(
      resolveBranchForkIndex(
        standaloneThenTurn,
        [100, 105, 110, 210, 220],
        { forkAfterRowId: 11, forkMessageCount: null, startedAt: 200 },
        [10, undefined, 12, 13, 14]
      )
    ).toBe(3)

    // Fallback paths (forkMessageCount / startedAt) also never split a run of standalone tool-call groups.
    expect(
      resolveBranchForkIndex(
        standaloneThenTurn,
        [100, 205, 210, 220, 230],
        { forkAfterRowId: null, forkMessageCount: 2, startedAt: 200 }
      )
    ).toBe(3)
    expect(
      resolveBranchForkIndex(
        standaloneThenTurn,
        [100, 205, 210, 220, 230],
        { forkAfterRowId: null, forkMessageCount: null, startedAt: 200 }
      )
    ).toBe(3)
  })

  it('keeps an exact durable row boundary between standalone groups instead of snapping past it', () => {
    const inheritedReplyThenWidgets = buildGroups('0:a1:assistant:1\n1:a2:assistant:1\n2:a3:assistant:1\n3:u1:user:1')
    const allStandalone = buildGroups('0:a1:assistant:1\n1:a2:assistant:1\n2:a3:assistant:1\n3:a4:assistant:1')

    // Fork after inherited row 11: rows 50+ belong to the branch's own widget replies, so the
    // divider must stay before row 50 rather than sliding to the end of the standalone run.
    expect(
      resolveBranchForkIndex(
        inheritedReplyThenWidgets,
        [100, 105, 110, 115],
        { forkAfterRowId: 11, forkMessageCount: null, startedAt: 200 },
        [10, 11, 50, 60]
      )
    ).toBe(2)
    expect(
      resolveBranchForkIndex(
        allStandalone,
        [100, 105, 110, 115],
        { forkAfterRowId: 11, forkMessageCount: null, startedAt: 200 },
        [10, 11, 50, 51]
      )
    ).toBe(2)
  })

  it('keeps the divider before a branch reply that starts a turn after a hidden prompt', () => {
    const standaloneReplies = buildGroups('0:a1:assistant:1\n1:a2:assistant:1\n2:a3:assistant:1')
    const hiddenPromptFlags = [false, false, true]

    // Two inherited standalone replies, then a child reply after a hidden prompt: the hidden
    // prompt makes the child reply a real turn boundary in every fallback tier.
    expect(
      resolveBranchForkIndex(
        standaloneReplies,
        [100, 110, 300],
        { forkAfterRowId: null, forkMessageCount: 2, startedAt: 200 },
        [],
        hiddenPromptFlags
      )
    ).toBe(2)
    expect(
      resolveBranchForkIndex(
        standaloneReplies,
        [100, 110, 300],
        { forkAfterRowId: null, forkMessageCount: null, startedAt: 200 },
        [],
        hiddenPromptFlags
      )
    ).toBe(2)
    // Durable-row tier lands on the same synthetic-row boundary; the flag keeps it at 2.
    expect(
      resolveBranchForkIndex(
        standaloneReplies,
        [100, 110, 300],
        { forkAfterRowId: 11, forkMessageCount: null, startedAt: 200 },
        [10, undefined, 12],
        hiddenPromptFlags
      )
    ).toBe(2)

    // Inherited standalone tool runs without the hidden-prompt flag still snap cleanly past the run.
    expect(
      resolveBranchForkIndex(
        standaloneReplies,
        [100, 110, 300],
        { forkAfterRowId: null, forkMessageCount: 2, startedAt: 200 }
      )
    ).toBe(3)
    expect(
      resolveBranchForkIndex(
        standaloneReplies,
        [100, 110, 300],
        { forkAfterRowId: null, forkMessageCount: null, startedAt: 200 }
      )
    ).toBe(3)
  })

  it('keeps the divider before branch replies when folded rows sit between the visible rows and the fork row', () => {
    const replies = buildGroups('0:a1:assistant:1\n1:a2:assistant:1')

    // Folded role='tool' rows or an empty closing row put the previous visible row (10) below
    // forkAfterRowId (11); row 50 is still the branch's own reply, so the divider stays at 1.
    expect(
      resolveBranchForkIndex(
        replies,
        [100, 300],
        { forkAfterRowId: 11, forkMessageCount: null, startedAt: 200 },
        [10, 50]
      )
    ).toBe(1)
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
    expect(markers[0].textContent).toContain('Branched from Auth refactor')

    // Confirm exact DOM order: inherited turn -> fork marker -> branch turn.
    const contentChildren = [...container.querySelector('[data-slot="aui_thread-content"]')!.children]
    const slots = contentChildren
      .map(el => el.getAttribute('data-slot'))
      .filter(slot => slot === 'aui_message-group' || slot === 'branch-fork-marker')

    expect(slots).toEqual(['aui_message-group', 'branch-fork-marker', 'aui_message-group'])
    // Only the row above the divider gives up its bottom gap.
    expect([...container.querySelectorAll('[data-before-fork]')]).toEqual([markers[0].previousElementSibling])

    const parentButton = screen.getByRole('button', { name: 'Open parent chat: Auth refactor' })

    fireEvent.click(parentButton)
    expect(screen.getByTestId('route-path').textContent).toBe(sessionRoute('parent-chat'))
  })

  it.each([
    // A listed chat after a live refresh: the list's chain plus the fetched row's own parent.
    ['refreshed', { _lineage_ids: ['root-chat', 'continued-chat'], _lineage_root_id: 'root-chat' }, 0],
    // Opened by id: no chain, only the gateway's word that this is a continuation.
    ['opened by id', { continuation_kind: 'compression' as const }, 0],
    // An older gateway sends neither, but the refresh kept the list's root.
    ['older gateway', { _lineage_root_id: 'root-chat' }, 0],
    // An unmarked fork (API, ACP) that was compacted later is still a fork of a chat outside its chain.
    ['compacted fork', { _lineage_ids: ['fork-root', 'continued-chat'], _lineage_root_id: 'fork-root' }, 1]
  ])('draws a fork divider in a compacted chat only for a real fork (%s)', async (_shape, lineage, dividers) => {
    const parent = makeSessionInfo({ id: 'root-chat', started_at: 100, title: 'Original chat' })
    const continuation = makeSessionInfo({
      ...lineage,
      id: 'continued-chat',
      parent_session_id: 'root-chat',
      started_at: 200,
      title: 'Continued chat'
    })

    $sessions.set([parent, continuation])

    const messages = [
      makeUserMsg('u1', 'Before compression', 100),
      makeAssistantMsg('a1', 'Original reply', 110),
      makeUserMsg('u2', 'After compression', 210),
      makeAssistantMsg('a2', 'Continued reply', 220)
    ]

    const { container } = render(<ThreadHarness messages={messages} sessionId="continued-chat" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    expect(container.querySelectorAll('[data-slot="aui_message-group"]')).toHaveLength(2)
    expect(container.querySelectorAll('[data-slot="branch-fork-marker"]')).toHaveLength(dividers)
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

  it('places the fork marker strictly between a tool-backed parent turn and the first new branch prompt even with restamped timestamps', async () => {
    const parent = makeSessionInfo({ id: 'parent-tools', started_at: 100, title: 'Tool parent' })
    const branch = makeSessionInfo({
      _branched_from: 'parent-tools',
      fork_after_row_id: 14,
      id: 'branch-tools',
      parent_session_id: 'parent-tools',
      started_at: 200,
      title: 'Tool parent #2'
    })
    $sessions.set([parent, branch])

    // Inherited messages carry restamped timestamps >= started_at (seeded branch shape) and rowIds 10..14
    // because role='tool' rows 11-13 were folded into assistant row 14.
    const messages = [
      makeUserMsg('u1', 'Inherited prompt', 201, 10),
      makeAssistantMsg('a1', 'Inherited tool-backed reply', 202, 14),
      makeUserMsg('u2', 'First new branch prompt', 205, 15),
      makeAssistantMsg('a2', 'Branch reply', 206, 16)
    ]

    const { container } = render(<ThreadHarness messages={messages} sessionId="branch-tools" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    const contentChildren = [...container.querySelector('[data-slot="aui_thread-content"]')!.children]
    const slots = contentChildren
      .map(el => el.getAttribute('data-slot'))
      .filter(slot => slot === 'aui_message-group' || slot === 'branch-fork-marker')

    expect(slots).toEqual(['aui_message-group', 'branch-fork-marker', 'aui_message-group'])
  })

  it('suppresses the false top-of-window fork marker when olderAvailable is true and only post-fork turns are loaded', async () => {
    const parent = makeSessionInfo({ id: 'parent-win', started_at: 100, title: 'Long parent' })
    const branch = makeSessionInfo({
      _branched_from: 'parent-win',
      fork_after_row_id: 50,
      id: 'branch-win',
      parent_session_id: 'parent-win',
      started_at: 200,
      title: 'Long branch'
    })
    $sessions.set([parent, branch])

    const messages = [
      makeUserMsg('u10', 'Post-fork turn 10', 400, 80),
      makeAssistantMsg('a10', 'Reply 10', 401, 81)
    ]

    const { container } = render(<ThreadHarness messages={messages} olderAvailable={true} sessionId="branch-win" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    expect(container.querySelector('[data-slot="branch-fork-marker"]')).toBeNull()
  })

  it('isolates parent lookup by owner, passes ownerRoute on in-place click, and skips resume request on Cmd-click', async () => {
    const wrongOwnerParent = makeSessionInfo({
      connection_id: 'local',
      id: 'shared-parent',
      profile: 'default',
      title: 'Wrong Profile Parent'
    })
    const remoteBranch = makeSessionInfo({
      _branched_from: 'shared-parent',
      connection_id: 'remote-1',
      fork_after_row_id: 10,
      id: 'remote-branch',
      parent_session_id: 'shared-parent',
      profile: 'work',
      started_at: 200,
      title: 'Remote branch'
    })
    $sessions.set([wrongOwnerParent, remoteBranch])

    const messages = [
      makeUserMsg('u1', 'Inherited', 100, 9),
      makeAssistantMsg('a1', 'Inherited reply', 101, 10),
      makeUserMsg('u2', 'New branch turn', 210, 11)
    ]

    const { container } = render(<ThreadHarness messages={messages} sessionId="remote-branch" />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    // Must NOT borrow the title from the other profile's same-ID row.
    expect(container.textContent).not.toContain('Wrong Profile Parent')
    const link = container.querySelector<HTMLButtonElement>('[data-slot="branch-fork-parent-link"]')!

    // Cmd-click opens as tab without mutating $sessionResumeRequest.
    fireEvent.click(link, { metaKey: true })
    expect($sessionResumeRequest.get()).toBeNull()

    // In-place click passes the branch's exact ownerRoute to requestSessionResume.
    fireEvent.click(link)
    expect($sessionResumeRequest.get()).toMatchObject({
      ownerRoute: { connectionId: 'remote-1', profile: 'work' },
      sessionId: 'shared-parent'
    })
  })

  it('masks a locked parent session title in the branch fork marker', async () => {
    const lockedParent = makeSessionInfo({
      connection_id: 'local',
      id: 'locked-parent',
      profile: 'default',
      title: 'Secret Parent Conversation'
    })
    const childBranch = makeSessionInfo({
      _branched_from: 'locked-parent',
      connection_id: 'local',
      fork_after_row_id: 10,
      id: 'child-branch',
      parent_session_id: 'locked-parent',
      profile: 'default',
      started_at: 200,
      title: 'Public child branch'
    })
    $sessions.set([lockedParent, childBranch])
    $chatLock.set({
      cooldownUntil: null,
      failedAttempts: 0,
      hasPasscode: true,
      hasRecoveryPassphrase: true,
      lockedSessionIds: ['locked-parent'],
      settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
      stateError: null,
      unlockedSessionIds: []
    })

    try {
      const messages = [
        makeUserMsg('u1', 'Inherited', 100, 9),
        makeAssistantMsg('a1', 'Inherited reply', 101, 10),
        makeUserMsg('u2', 'New branch turn', 210, 11)
      ]

      const { container } = render(<ThreadHarness messages={messages} sessionId="child-branch" />)

      await act(async () => {
        await new Promise<void>(resolve => window.setTimeout(resolve, 0))
      })

      expect(container.textContent).not.toContain('Secret Parent Conversation')
      expect(container.textContent).toContain('Locked chat')
    } finally {
      resetChatLockForTests()
    }
  })
})
