// The Inbox's read receipt against the real chat surface: an unproven warm-cache resume binds the
// runtime at once but shows the session loader until `session.activate` and the transcript read
// prove its rows, and the switch mask expires on its own timer meanwhile. The receipt must wait for
// the pane to show the transcript, never fire on the loader, and drop when the person leaves first.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { assistantTextPart, type ChatMessage } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeSessionId, $messages, $selectedStoredSessionId, $sessions } from '@/store/session'
import { $chatViewCover, whenSessionDisplayed } from '@/store/session-display'
import { $sessionStates, publishSessionState } from '@/store/session-states'

vi.mock('@/components/assistant-ui/thread', async () => {
  const React = await import('react')

  return {
    Thread: ({ loading }: { loading?: string }) =>
      React.createElement('div', { 'data-testid': 'thread' }, loading === 'session' ? 'loading' : 'transcript')
  }
})
vi.mock('@/components/Backdrop', () => ({ Backdrop: () => null }))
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
vi.mock('./hooks/use-file-drop-zone', () => ({ useFileDropZone: () => ({ dragKind: null, dropHandlers: {} }) }))
vi.mock('./sidebar/session-actions-menu', () => ({ SessionActionsMenu: () => null }))

const { ChatView } = await import('./index')

const result = (): ChatMessage => ({ id: 'r1', parts: [assistantTextPart('The result')], role: 'assistant' })
const frame = () => new Promise<void>(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)))

// Several frames: long enough for any paint wait, and nothing here holds the switch mask (it expired).
async function frames(n = 4) {
  for (let i = 0; i < n; i += 1) {
    await act(frame)
  }
}

function mountChat() {
  const noop = vi.fn()

  const props = Object.fromEntries(
    [
      'onAddContextRef',
      'onAddUrl',
      'onAttachDroppedItems',
      'onAttachImageBlob',
      'onBranchInNewChat',
      'onCancel',
      'onDeleteSelectedSession',
      'onEdit',
      'onPasteClipboardImage',
      'onPickFiles',
      'onPickFolders',
      'onPickImages',
      'onReload',
      'onRemoveAttachment',
      'onRetryResume',
      'onSteer',
      'onSubmit',
      'onThreadMessagesChange',
      'onToggleSelectedPin',
      'onTranscribeAudio'
    ].map(name => [name, noop])
  )

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/a']}>
        <ChatView gateway={null} {...(props as unknown as Omit<Parameters<typeof ChatView>[0], 'gateway'>)} />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

beforeEach(() => {
  vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
  $chatViewCover.set('none')
  $sessions.set([{ id: 'a', message_count: 3, title: 'Result' } as never])
  $messages.set([])
  $sessionStates.set({})
  // Warm-cache resume: the runtime is bound to `a` at once, its cached rows held back (empty view).
  publishSessionState('rt-a', createClientSessionState('a'))
  $activeSessionId.set('rt-a')
  $selectedStoredSessionId.set('a')
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $messages.set([])
  $sessions.set([])
  $sessionStates.set({})
})

describe('Inbox read receipt on the real chat surface', () => {
  it('waits through a slow activation on the loader and fires once the transcript is painted', async () => {
    const { container, getByTestId } = mountChat()
    const then = vi.fn()
    whenSessionDisplayed('a', then, { purpose: 'inbox', versioned: true })

    await frames()
    expect(getByTestId('thread').textContent).toBe('loading')
    expect(container.querySelector('[data-chat-surface]')?.hasAttribute('data-session-switching')).toBe(false)
    expect(then).not.toHaveBeenCalled() // bound, viewed, unmasked: still only the loader on screen

    act(() => publishSessionState('rt-a', createClientSessionState('a', [result()]))) // activate + read land
    expect(container.querySelector('[data-chat-surface]')?.getAttribute('data-session-transcript')).toBe('a')
    await frames()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it('never marks read when the person leaves while the loader is still up', async () => {
    mountChat()
    const then = vi.fn()
    whenSessionDisplayed('a', then, { purpose: 'inbox', versioned: true })
    await frames()

    act(() => {
      $selectedStoredSessionId.set('b')
      publishSessionState('rt-b', createClientSessionState('b', [result()]))
      $activeSessionId.set('rt-b')
    })
    await frames()
    act(() => publishSessionState('rt-a', createClientSessionState('a', [result()]))) // a's read lands late
    await frames()
    expect(then).not.toHaveBeenCalled()
  })
})
