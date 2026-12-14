import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, within } from '@testing-library/react'
import { atom, computed } from 'nanostores'
import type * as React from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneGroupContext } from '@/components/pane-shell/pane-visibility'
import { registry } from '@/contrib'
import { CHAT_HEADER_IDENTITY_AREA, type ChatHeaderIdentityContribution } from '@/lib/chat-header-identity'
import { assistantTextPart, type ChatMessage } from '@/lib/chat-messages'
import { publishSimpleChatChipHost, simpleChatChipHostId } from '@/lib/simple-chat-chip-host'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $profiles } from '@/store/profile'
import {
  $activeSessionId,
  $awaitingResponse,
  $busy,
  $contextSuggestions,
  $currentCwd,
  $currentModel,
  $currentProvider,
  $freshDraftReady,
  $gatewayState,
  $messages,
  $selectedStoredSessionId,
  $sessions
} from '@/store/session'
import { $botChatScopes } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'

import { type SessionView, SessionViewProvider } from './session-view'

import { ChatView } from './index'

vi.mock('@/components/assistant-ui/thread', async () => {
  const React = await import('react')

  return { Thread: () => React.createElement('div', { 'data-testid': 'thread' }) }
})
vi.mock('@/components/Backdrop', async () => {
  const React = await import('react')

  return { Backdrop: () => React.createElement('div', { 'data-testid': 'backdrop' }) }
})
vi.mock('@/components/prompt-overlays', () => ({ PromptOverlays: () => null }))
vi.mock('@/components/chat/vibe-hearts', () => ({ COMPOSER_HEART_CONFIG: {}, HeartField: () => null }))
vi.mock('@/lib/model-options', () => ({
  currentModelCapabilities: () => undefined,
  modelOptionsQueryKey: (...parts: unknown[]) => ['model-options', ...parts],
  requestModelOptions: vi.fn(async () => ({ models: [] }))
}))
vi.mock('./chat-drop-overlay', () => ({ ChatDropOverlay: () => null }))
vi.mock('./chat-switch-indicator', () => ({ ChatSwitchIndicator: () => null }))
vi.mock('./composer', () => ({ ChatBar: () => null, ChatBarFallback: () => null }))
vi.mock('./hooks/use-file-drop-zone', () => ({
  useFileDropZone: () => ({ dragKind: null, dropHandlers: {} })
}))
vi.mock('./sidebar/session-actions-menu', async () => {
  const React = await import('react')

  return {
    SessionActionsMenu: ({ children }: { children: React.ReactNode }) =>
      React.createElement('div', { 'data-testid': 'session-actions-menu' }, children)
  }
})

function assistantMessage(id: string, text: string): ChatMessage {
  return { id, parts: [assistantTextPart(text)], role: 'assistant' }
}

function chatProps() {
  return {
    gateway: null,
    onAddContextRef: vi.fn(),
    onAddUrl: vi.fn(),
    onAttachDroppedItems: vi.fn(),
    onAttachImageBlob: vi.fn(),
    onBranchInNewChat: vi.fn(),
    onCancel: vi.fn(),
    onDeleteSelectedSession: vi.fn(),
    onEdit: vi.fn(),
    onPasteClipboardImage: vi.fn(),
    onPickFiles: vi.fn(),
    onPickFolders: vi.fn(),
    onPickImages: vi.fn(),
    onReload: vi.fn(),
    onRemoveAttachment: vi.fn(),
    onRetryResume: vi.fn(),
    onSteer: vi.fn(),
    onSubmit: vi.fn(),
    onThreadMessagesChange: vi.fn(),
    onToggleSelectedPin: vi.fn(),
    onTranscribeAudio: vi.fn()
  }
}

function tileView(storedId: string, messages: ChatMessage[]): SessionView {
  const $messages = atom(messages)

  return {
    kind: 'tile',
    $awaitingResponse: atom(false),
    $busy: atom(false),
    $cwd: atom('/work'),
    $fast: atom(false),
    $lastVisibleIsUser: atom(false),
    $messages,
    $messagesEmpty: computed($messages, value => value.length === 0),
    $model: atom('test-model'),
    $provider: atom('test-provider'),
    $reasoningEffort: atom(''),
    $reasoningEffortPending: atom(false),
    $reasoningEffortWire: atom(''),
    $runtimeId: atom('runtime-tile-bot-chat'),
    $storedId: atom(storedId),
    $transcriptStoredId: atom(storedId),
    $turnStartedAt: atom(null)
  }
}

const IDENTITIES: Record<string, string> = {
  'hidden-bot-chat': 'Ada Lovelace',
  'regular-chat': '',
  'tile-bot-chat': 'Boris'
}

function renderInApp(ui: React.ReactNode) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <PaneGroupContext.Provider value="test-group">{ui}</PaneGroupContext.Provider>
      </MemoryRouter>
    </QueryClientProvider>
  )
}

describe('floating chat identity chip', () => {
  let dispose: (() => void) | undefined

  beforeEach(() => {
    setPortalPreferred(true)
    $profiles.set([
      {
        has_env: false,
        is_default: true,
        model: null,
        name: 'default',
        path: '/p/default',
        provider: null,
        skill_count: 0
      },
      {
        has_env: false,
        is_default: false,
        model: null,
        name: 'research',
        path: '/p/research',
        provider: null,
        skill_count: 0
      }
    ])
    $activeSessionId.set('runtime-bot')
    $awaitingResponse.set(false)
    $busy.set(false)
    $contextSuggestions.set([])
    $currentCwd.set('/work')
    $currentModel.set('test-model')
    $currentProvider.set('test-provider')
    $freshDraftReady.set(false)
    $gatewayState.set('closed')
    $messages.set([assistantMessage('answer-1', 'Hello')])
    $selectedStoredSessionId.set('hidden-bot-chat')
    // Canonical Bot Chats are hidden and never listed.
    $sessions.set([])
    $botChatScopes.set({
      'hidden-bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' },
      'tile-bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:boris', workspaceTabTitle: 'Bot Chat' }
    } as never)

    const contribution: ChatHeaderIdentityContribution = {
      resolve: ({ sessionId }) =>
        sessionId === 'regular-chat' || !sessionId
          ? null
          : {
              badge: <span data-testid="identity-badge">A</span>,
              title: IDENTITIES[sessionId] as string
            }
    }

    dispose = registry.register({ area: CHAT_HEADER_IDENTITY_AREA, data: contribution, id: 'test:identity-bar' })
  })

  afterEach(() => {
    dispose?.()
    setPortalPreferred(false)
    $profiles.set([])
    dispose = undefined
    cleanup()
    $activeSessionId.set(null)
    $busy.set(false)
    $awaitingResponse.set(false)
    $contextSuggestions.set([])
    $currentCwd.set('')
    $currentModel.set('')
    $currentProvider.set('')
    $freshDraftReady.set(false)
    $gatewayState.set('idle')
    $messages.set([])
    $selectedStoredSessionId.set(null)
    $sessions.set([])
    $botChatScopes.set({})
  })

  it('drops the floating identity chip in the Advanced bot-mode agent chat', () => {
    renderInApp(<ChatView {...chatProps()} />)

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('drops the floating identity chip in a bot-mode agent chat tile', () => {
    renderInApp(
      <SessionViewProvider value={tileView('tile-bot-chat', [assistantMessage('tile-1', 'Hi')])}>
        <ChatView {...chatProps()} />
      </SessionViewProvider>
    )

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('renders nothing for a non-bot chat on a single-agent setup', () => {
    $profiles.set([
      {
        has_env: false,
        is_default: true,
        model: null,
        name: 'default',
        path: '/p/default',
        provider: null,
        skill_count: 0
      }
    ])
    $selectedStoredSessionId.set('regular-chat')
    $activeSessionId.set('runtime-regular')
    renderInApp(<ChatView {...chatProps()} />)

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('shows the owning core agent on a populated regular chat once two agents exist', () => {
    $selectedStoredSessionId.set('regular-chat')
    $activeSessionId.set('runtime-regular')
    $sessions.set([
      { connection_id: 'local', id: 'regular-chat', message_count: 2, profile: 'research', title: 'Notes' } as never
    ])
    renderInApp(<ChatView {...chatProps()} />)

    const chip = screen.getByTestId('chat-agent-chip')
    expect(screen.getByText('research')).toBeTruthy()
    // The floating chip stays inside the chat stage and is marked for the
    // left-aligned placement CSS (HADESK-584) rather than the Simple band.
    expect(chip.closest('[data-chat-surface]')).toBeTruthy()
    expect(chip.closest('.chat-agent-chip-anchor')?.getAttribute('data-placement')).toBe('floating')
  })

  it('portals the chip into the Simple-mode band host', () => {
    const host = window.document.createElement('div')
    host.id = simpleChatChipHostId('test-group')
    window.document.body.append(host)
    const unpublish = publishSimpleChatChipHost(host.id, host)
    previewInterfaceMode('simple')

    try {
      renderInApp(<ChatView {...chatProps()} />)

      expect(within(host).getByTestId('chat-agent-chip')).toBeTruthy()
    } finally {
      previewInterfaceMode(null)
      unpublish()
      host.remove()
    }
  })

  it('never renders the chip in Classic', () => {
    setPortalPreferred(false)
    renderInApp(<ChatView {...chatProps()} />)

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('renders nothing while the conversation is still empty', () => {
    $messages.set([])
    renderInApp(<ChatView {...chatProps()} />)

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })
})
