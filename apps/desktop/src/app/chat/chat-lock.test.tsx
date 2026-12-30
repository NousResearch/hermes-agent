// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ChatHeader } from '@/app/chat/chat-header'
import { ChatLockButton } from '@/app/chat/chat-lock-button'
import { ChatLockDialogsHost } from '@/app/chat/chat-lock-dialogs'
import { ChatView } from '@/app/chat/index'
import { mergeSearchResults } from '@/app/chat/sidebar/index'
import { buildSessionLockActionItems } from '@/app/chat/sidebar/session-lock-menu-items'
import { LockedPortalRowMark, useMaskedPortalRow } from '@/app/chat/sidebar/session-lock-row'
import { SidebarSessionRow } from '@/app/chat/sidebar/session-row'
import { sessionRowDetails } from '@/app/chat/sidebar/session-row-details'
import { ChatLockSettingsSection } from '@/app/settings/chat-lock-settings'
import { ConfirmHost } from '@/components/confirm-host'
import type { ChatLockActionResult, ChatLockSnapshot, DesktopChatLockBridge } from '@/global'
import type { SessionSearchResult } from '@/hermes'
import { en } from '@/i18n/en'
import { chatMessageText } from '@/lib/chat-messages'
import { hostHas } from '@/lib/host-capabilities'
import { sessionMatchesSearch } from '@/lib/session-search'
import {
  $chatLock,
  DEFAULT_CHAT_LOCK_SETTINGS,
  ensureChatLockSync,
  isSessionLockedHidden,
  resetChatLockForTests,
  useIsSessionLockedHidden,
  useSessionLockState
} from '@/store/chat-lock'
import { $messages, $selectedStoredSessionId, $sessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

vi.mock('@/components/assistant-ui/thread', () => ({
  Thread: () => {
    const messages = useStore($messages)

    return (
      <div data-testid="mock-thread">
        {messages.map(message => (
          <p key={message.id}>{chatMessageText(message)}</p>
        ))}
      </div>
    )
  }
}))

vi.mock('@/app/chat/composer', () => ({
  ChatBar: () => <div data-testid="mock-chat-bar" />,
  ChatBarFallback: () => null
}))

vi.mock('@/components/prompt-overlays', () => ({
  PromptOverlays: () => <div data-testid="mock-prompt-overlays" />
}))

const SECRET_MESSAGE = 'TOP_SECRET_TRANSCRIPT_PAYLOAD_991'
const SECRET_TITLE = 'Confidential Merger Plan'
const SECRET_PREVIEW = 'Offer $42M before Friday'

function makeSnapshot(overrides: Partial<ChatLockSnapshot> = {}): ChatLockSnapshot {
  return {
    cooldownUntil: null,
    failedAttempts: 0,
    hasPasscode: true,
    hasRecoveryPassphrase: true,
    lockedSessionIds: ['sess-secret'],
    settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
    stateError: null,
    unlockedSessionIds: [],
    ...overrides
  }
}

function makeSession(overrides: Partial<SessionInfo> & { id: string }): SessionInfo {
  return {
    ended_at: null,
    input_tokens: 0,
    is_active: false,
    last_active: 1_700_000_000,
    message_count: 4,
    model: null,
    output_tokens: 0,
    preview: null,
    source: 'desktop',
    started_at: 1_700_000_000,
    title: null,
    tool_call_count: 0,
    ...overrides
  }
}

function installDesktopLockBridge(initial: ChatLockSnapshot = makeSnapshot()) {
  let current = initial
  const listeners = new Set<(snapshot: ChatLockSnapshot) => void>()

  const emit = (next: ChatLockSnapshot) => {
    current = next
    bridge.snapshot = next
    listeners.forEach(listener => listener(next))
  }

  const bridge: DesktopChatLockBridge = {
    changePasscode: vi.fn(async () => ({ ok: true, snapshot: current })),
    revealLockFile: vi.fn(async () => false),
    lockAll: vi.fn(async () => {
      const next = { ...current, unlockedSessionIds: [] }
      emit(next)

      return next
    }),
    lockSession: vi.fn(async (sessionId: string) => {
      const lockedSessionIds = current.lockedSessionIds.includes(sessionId)
        ? current.lockedSessionIds
        : [...current.lockedSessionIds, sessionId]
      const next = {
        ...current,
        lockedSessionIds,
        unlockedSessionIds: current.unlockedSessionIds.filter(id => id !== sessionId)
      }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    onChanged: vi.fn(listener => {
      listeners.add(listener)

      return () => {
        listeners.delete(listener)
      }
    }),
    regenerateRecoveryPassphrase: vi.fn(async () => {
      const next = { ...current, hasRecoveryPassphrase: true }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    removeLock: vi.fn(async (sessionId: string) => {
      const next = {
        ...current,
        lockedSessionIds: current.lockedSessionIds.filter(id => id !== sessionId),
        unlockedSessionIds: current.unlockedSessionIds.filter(id => id !== sessionId)
      }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    resetPasscode: vi.fn(async (recoveryPassphrase: string): Promise<ChatLockActionResult> => {
      if (!current.hasRecoveryPassphrase) {
        return { error: 'no_recovery_passphrase', ok: false, snapshot: current }
      }

      if (recoveryPassphrase !== 'valid-recovery-passphrase') {
        return { error: 'wrong_recovery_passphrase', ok: false, snapshot: current }
      }

      const next = makeSnapshot({
        hasPasscode: false,
        hasRecoveryPassphrase: false,
        lockedSessionIds: [],
        settings: current.settings,
        unlockedSessionIds: []
      })
      emit(next)

      return { ok: true, snapshot: next }
    }),
    setPasscode: vi.fn(async () => {
      const next = { ...current, hasPasscode: true }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    snapshot: current,
    status: vi.fn(async () => current),
    unlockSession: vi.fn(async (sessionId: string, passcode: string): Promise<ChatLockActionResult> => {
      if (passcode !== 'open-sesame') {
        const failedAttempts = current.failedAttempts + 1
        const cooldownUntil = failedAttempts >= 5 ? Date.now() + 30_000 : null
        const next = { ...current, cooldownUntil, failedAttempts }
        emit(next)

        return { error: cooldownUntil ? 'cooldown' : 'wrong_passcode', ok: false, snapshot: next }
      }

      const next = {
        ...current,
        cooldownUntil: null,
        failedAttempts: 0,
        unlockedSessionIds: [...new Set([...current.unlockedSessionIds, sessionId])]
      }
      emit(next)

      return { ok: true, snapshot: next }
    }),
    updateSettings: vi.fn(async patch => {
      const next = { ...current, settings: { ...current.settings, ...patch } }
      emit(next)

      return next
    })
  }

  delete window.document.documentElement.dataset.hermesDesktopHost
  window.hermesDesktop = { ...window.hermesDesktop, chatLock: bridge } as unknown as typeof window.hermesDesktop
  ensureChatLockSync()

  return { bridge, emit }
}

function makeChatViewProps() {
  return {
    gateway: null,
    onAddContextRef: vi.fn(),
    onAddUrl: vi.fn(),
    onAttachDroppedItems: vi.fn(),
    onAttachImageBlob: vi.fn(),
    onAttachPastedText: vi.fn(),
    onCancel: vi.fn(),
    onDeleteSelectedSession: vi.fn(),
    onEdit: vi.fn(async () => undefined),
    onPasteClipboardImage: vi.fn(),
    onPickFiles: vi.fn(),
    onPickFolders: vi.fn(),
    onPickImages: vi.fn(),
    onReload: vi.fn(async () => undefined),
    onRemoveAttachment: vi.fn(),
    onRetryResume: vi.fn(),
    onSteer: vi.fn(() => true),
    onSubmit: vi.fn(() => true),
    onThreadMessagesChange: vi.fn(),
    onToggleSelectedPin: vi.fn()
  }
}

const SECRET_SESSION = makeSession({
  cwd: '/secret/project',
  git_branch: 'secret-branch',
  id: 'sess-secret',
  preview: SECRET_PREVIEW,
  title: SECRET_TITLE
})

const OPEN_SESSION = makeSession({
  id: 'sess-open',
  last_active: 1_700_000_100,
  message_count: 2,
  preview: 'Public release notes',
  started_at: 1_700_000_100,
  title: 'Release checklist'
})

function PortalRowHarness({ row }: { row: SessionInfo }) {
  const { locked, title } = useMaskedPortalRow(row, row.title || '')

  return (
    <div data-testid="portal-row-harness">
      {locked && <LockedPortalRowMark />}
      <span>{title}</span>
    </div>
  )
}

function renderChatView() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } }
  })

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={['/sessions/sess-secret']}>
        <ChatView {...makeChatViewProps()} />
        <ChatLockDialogsHost />
        <ConfirmHost />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

describe('Chat lock UI behavior contracts', () => {
  let originalDesktop: typeof window.hermesDesktop | undefined

  beforeEach(() => {
    originalDesktop = window.hermesDesktop
    resetChatLockForTests()
    delete window.document.documentElement.dataset.hermesDesktopHost
    $sessions.set([])
    $messages.set([])
    $selectedStoredSessionId.set(null)
  })

  afterEach(() => {
    cleanup()
    resetChatLockForTests()
    delete window.document.documentElement.dataset.hermesDesktopHost
    $sessions.set([])
    $messages.set([])
    $selectedStoredSessionId.set(null)

    if (originalDesktop === undefined) {
      delete (window as { hermesDesktop?: unknown }).hermesDesktop
    } else {
      window.hermesDesktop = originalDesktop
    }
  })

  it('does not mount transcript DOM while locked, shows wrong-passcode error, and mounts transcript after unlock', async () => {
    installDesktopLockBridge()
    $sessions.set([SECRET_SESSION])
    $selectedStoredSessionId.set('sess-secret')
    $messages.set([
      {
        id: 'm-1',
        parts: [{ text: SECRET_MESSAGE, type: 'text' }],
        role: 'assistant',
        timestamp: Date.now()
      }
    ])

    const { container } = renderChatView()

    // Locked view renders; real transcript DOM is NOT mounted anywhere.
    expect(screen.getByTestId('locked-chat-surface')).toBeTruthy()
    expect(screen.queryByTestId('mock-thread')).toBeNull()
    expect(screen.queryByTestId('mock-chat-bar')).toBeNull()
    expect(container.textContent).not.toContain(SECRET_MESSAGE)
    expect(container.textContent).not.toContain(SECRET_TITLE)

    // Wrong passcode shows error alert without revealing transcript.
    const input = screen.getByLabelText(en.chatLock.passcodeLabel)
    fireEvent.change(input, { target: { value: 'wrong-code' } })
    fireEvent.submit(input.closest('form')!)

    await waitFor(() => {
      expect(screen.getByRole('alert').textContent).toContain(en.chatLock.wrongPasscode)
    })
    expect(screen.queryByTestId('mock-thread')).toBeNull()

    // Valid passcode unlocks and mounts the transcript DOM.
    fireEvent.change(input, { target: { value: 'open-sesame' } })
    fireEvent.submit(input.closest('form')!)

    await waitFor(() => {
      expect(screen.getByTestId('mock-thread')).toBeTruthy()
    })
    expect(screen.queryByTestId('locked-chat-surface')).toBeNull()
    expect(screen.getByTestId('mock-thread').textContent).toContain(SECRET_MESSAGE)
  })

  it('resets passcode only via recovery passphrase, and disables reset for legacy users with no recovery passphrase', async () => {
    const { bridge } = installDesktopLockBridge(makeSnapshot({ hasRecoveryPassphrase: true }))
    $sessions.set([SECRET_SESSION])
    $selectedStoredSessionId.set('sess-secret')
    $messages.set([
      {
        id: 'm-1',
        parts: [{ text: SECRET_MESSAGE, type: 'text' }],
        role: 'assistant',
        timestamp: Date.now()
      }
    ])

    renderChatView()

    // Copy is "Reset with recovery passphrase" (not "Forgot passcode?").
    fireEvent.click(screen.getByRole('button', { name: 'Reset with recovery passphrase' }))

    const recoveryInput = await screen.findByLabelText('Recovery passphrase')
    fireEvent.change(recoveryInput, { target: { value: 'valid-recovery-passphrase' } })
    fireEvent.submit(recoveryInput.closest('form')!)

    await waitFor(() => {
      expect(bridge.resetPasscode).toHaveBeenCalledWith('valid-recovery-passphrase')
      expect(screen.getByTestId('mock-thread')).toBeTruthy()
      expect(screen.getByTestId('mock-thread').textContent).toContain(SECRET_MESSAGE)
    })

    // Legacy user without recovery verifier sees "No recovery passphrase set" and no reset button,
    // and sees "Set recovery passphrase" after unlocking.
    cleanup()
    installDesktopLockBridge(makeSnapshot({ hasRecoveryPassphrase: false }))
    $sessions.set([SECRET_SESSION])
    $selectedStoredSessionId.set('sess-secret')
    $messages.set([
      {
        id: 'm-1',
        parts: [{ text: SECRET_MESSAGE, type: 'text' }],
        role: 'assistant',
        timestamp: Date.now()
      }
    ])

    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={['/sessions/sess-secret']}>
          <ChatView {...makeChatViewProps()} />
          <ChatLockSettingsSection />
          <ChatLockDialogsHost />
        </MemoryRouter>
      </QueryClientProvider>
    )

    expect(screen.queryByRole('button', { name: 'Reset with recovery passphrase' })).toBeNull()
    expect(screen.getAllByText('No recovery passphrase set').length).toBeGreaterThanOrEqual(2)

    const input = screen.getByLabelText(en.chatLock.passcodeLabel)
    fireEvent.change(input, { target: { value: 'open-sesame' } })
    fireEvent.submit(input.closest('form')!)

    await waitFor(() => {
      expect(screen.getByTestId('mock-thread')).toBeTruthy()
    })
    expect(screen.getAllByRole('button', { name: 'Set recovery passphrase' }).length).toBeGreaterThanOrEqual(1)
  })

  it('masks sidebar titles/previews and header titles while locked in both Classic and Portal shells', () => {
    const { emit } = installDesktopLockBridge()
    $sessions.set([SECRET_SESSION])

    expect(
      sessionRowDetails(
        SECRET_SESSION,
        {
          messageCount: count => `${count} msgs`,
          toolCallCount: count => `${count} tools`
        },
        { locked: true }
      )
    ).toEqual({ metadata: '', preview: null })

    const classic = render(
      <div>
        <ChatHeader
          activeSessionId="rt-1"
          isRoutedSessionView={false}
          onDeleteSelectedSession={vi.fn()}
          onToggleSelectedPin={vi.fn()}
          selectedSessionId="sess-secret"
        />
        <SidebarSessionRow
          card
          isPinned={false}
          isSelected={false}
          onArchive={vi.fn()}
          onDelete={vi.fn()}
          onPin={vi.fn()}
          onResume={vi.fn()}
          onToggleUnread={vi.fn()}
          session={SECRET_SESSION}
          unread={false}
        />
        <PortalRowHarness row={SECRET_SESSION} />
      </div>
    )

    expect(classic.container.textContent).not.toContain(SECRET_TITLE)
    expect(classic.container.textContent).not.toContain(SECRET_PREVIEW)
    expect(classic.container.querySelectorAll('[data-slot="session-lock-icon"]').length).toBeGreaterThanOrEqual(2)
    expect(classic.getAllByText(en.chatLock.lockedChatTitle).length).toBeGreaterThanOrEqual(2)

    // Unlocking restores the real title and removes lock icons.
    act(() => {
      emit(makeSnapshot({ unlockedSessionIds: ['sess-secret'] }))
    })
    expect(classic.container.textContent).toContain(SECRET_TITLE)
    expect(classic.container.querySelectorAll('[data-slot="session-lock-icon"]').length).toBe(0)
  })

  it('excludes locked sessions from client and server search results until unlocked', () => {
    const { emit } = installDesktopLockBridge()
    $sessions.set([SECRET_SESSION, OPEN_SESSION])

    expect(sessionMatchesSearch(SECRET_SESSION, 'Confidential')).toBe(false)
    expect(sessionMatchesSearch(SECRET_SESSION, '42M')).toBe(false)
    expect(sessionMatchesSearch(SECRET_SESSION, 'sess-secret')).toBe(false)
    expect(sessionMatchesSearch(OPEN_SESSION, 'Release')).toBe(true)

    const serverHit: SessionSearchResult = {
      profile: 'default',
      session_id: 'sess-secret',
      session_started: 1_700_000_000,
      snippet: SECRET_PREVIEW,
      title: SECRET_TITLE
    } as SessionSearchResult

    const merged = mergeSearchResults(
      [SECRET_SESSION, OPEN_SESSION],
      'Confidential',
      [serverHit],
      new Map([['sess-secret', SECRET_SESSION]]),
      false
    )
    expect(merged).toEqual([])

    emit(makeSnapshot({ unlockedSessionIds: ['sess-secret'] }))
    expect(sessionMatchesSearch(SECRET_SESSION, 'Confidential')).toBe(true)
  })

  it('hides all chat lock UI controls in browser-hosted mode when hostHas("chatLock") is false', () => {
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    expect(hostHas('chatLock')).toBe(false)

    $chatLock.set(makeSnapshot())
    const menuItems = buildSessionLockActionItems({
      configured: false,
      hasPasscode: true,
      hidden: false,
      labels: {
        lockChat: en.chatLock.lockChat,
        lockNow: en.chatLock.lockNow,
        removeLock: en.chatLock.removeLock
      },
      sessionId: 'sess-secret'
    })
    expect(menuItems).toEqual([])

    const { container } = render(
      <div>
        <ChatLockButton sessionId="sess-secret" />
        <ChatLockSettingsSection />
      </div>
    )
    expect(container.querySelector('[data-slot="chat-lock-toggle"]')).toBeNull()
    expect(container.textContent).toBe('')
  })

  it('re-renders lock hooks and ChatLockGate when a compressed-tip session row populates with a locked lineage root', () => {
    installDesktopLockBridge(makeSnapshot({ lockedSessionIds: ['root-1'] }))
    $sessions.set([])
    $selectedStoredSessionId.set('tip-2')
    $messages.set([
      {
        id: 'm-tip',
        parts: [{ text: SECRET_MESSAGE, type: 'text' }],
        role: 'assistant',
        timestamp: Date.now()
      }
    ])

    function LineageHookProbe() {
      const hidden = useIsSessionLockedHidden('tip-2')
      const state = useSessionLockState('tip-2')

      return (
        <div
          data-configured={String(state.configured)}
          data-hidden={String(hidden)}
          data-state-hidden={String(state.hidden)}
          data-testid="lineage-hook-probe"
        />
      )
    }

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } }
    })

    const { container } = render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={['/sessions/tip-2']}>
          <LineageHookProbe />
          <ChatView {...makeChatViewProps()} />
        </MemoryRouter>
      </QueryClientProvider>
    )

    act(() => {
      $sessions.set([
        makeSession({
          _lineage_root_id: 'root-1',
          id: 'tip-2',
          title: 'Rotated Tip Secret'
        })
      ])
    })

    const probe = screen.getByTestId('lineage-hook-probe')
    expect(probe.getAttribute('data-hidden')).toBe('true')
    expect(probe.getAttribute('data-configured')).toBe('true')
    expect(probe.getAttribute('data-state-hidden')).toBe('true')
    expect(screen.getByTestId('locked-chat-surface')).toBeTruthy()
    expect(screen.queryByTestId('mock-thread')).toBeNull()
    expect(container.textContent).not.toContain(SECRET_MESSAGE)
  })

  it('fails closed in the renderer when chat-lock stateError is unreadable (#6)', () => {
    installDesktopLockBridge(
      makeSnapshot({
        hasPasscode: false,
        hasRecoveryPassphrase: false,
        lockedSessionIds: [],
        stateError: 'unreadable'
      })
    )
    $sessions.set([SECRET_SESSION])
    $selectedStoredSessionId.set('sess-secret')
    $messages.set([
      {
        id: 'm-unreadable',
        parts: [{ text: SECRET_MESSAGE, type: 'text' }],
        role: 'assistant',
        timestamp: Date.now()
      }
    ])

    expect(isSessionLockedHidden('sess-secret')).toBe(true)

    const { container } = renderChatView()
    expect(screen.getByTestId('locked-chat-surface')).toBeTruthy()
    expect(screen.getByText(en.chatLock.stateUnreadableTitle)).toBeTruthy()
    expect(screen.queryByTestId('mock-thread')).toBeNull()
    expect(container.textContent).not.toContain(SECRET_MESSAGE)
  })
})
