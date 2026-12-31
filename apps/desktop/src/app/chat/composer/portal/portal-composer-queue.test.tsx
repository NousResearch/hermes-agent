// @vitest-environment jsdom
/**
 * The card's one-line "Queued · sends when this run finishes" preview is the user's own next
 * message. Automatic wake-ups (a blocked Kanban card, a background result) are labelled by the
 * queue panel; showing them here read as if the user had typed them (#180007).
 */
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import type { QueuedPromptEntry } from '@/store/composer-queue'
import { setConnection } from '@/store/session'

import { type ComposerScope, ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { PortalComposer } from './portal-composer'

function useRuntime() {
  return useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })
}

const queued = (text: string, automatic = false): QueuedPromptEntry => ({
  attachments: [],
  automatic,
  id: text,
  queuedAt: 1,
  text
})

function Harness({ queuedPrompts }: { queuedPrompts: QueuedPromptEntry[] }) {
  const runtime = useRuntime()
  const scope: ComposerScope = MAIN_COMPOSER_SCOPE

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ComposerScopeProvider value={scope}>
            <PortalComposer
              announce={() => {}}
              attachments={[]}
              autoSpeak={false}
              busy
              canSteer={false}
              canSubmit
              composing={false}
              conversation={{
                active: false,
                levelStore: atom(0),
                micLevelStore: atom(0),
                muted: false,
                onEnd: vi.fn(),
                onStart: vi.fn(),
                onStopTurn: vi.fn(),
                onToggleMute: vi.fn(),
                status: 'idle',
                wordsStore: atom('')
              }}
              dictation={{
                activity: { elapsedSeconds: 0, levelStore: atom(0), status: 'idle' },
                cancel: vi.fn(),
                status: 'idle',
                stop: vi.fn(),
                stopAndSend: vi.fn()
              }}
              disabled={false}
              editorRef={{ current: null }}
              hasComposerPayload={false}
              input={<div contentEditable data-slot="composer-rich-input" role="textbox" />}
              model={{ canSwitch: false, model: 'm', provider: 'p' }}
              onDictate={vi.fn()}
              onInsertText={vi.fn()}
              onOpenUrlDialog={vi.fn()}
              onQueue={vi.fn()}
              onStartConversation={vi.fn()}
              onStop={vi.fn()}
              onToggleAutoSpeak={vi.fn()}
              queuedOverlapsDrawer={false}
              queuedPrompts={queuedPrompts}
              region={null}
              scopeKey="portal-composer-queue"
            />
          </ComposerScopeProvider>
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

beforeEach(() => {
  setConnection({ connectionId: 'local', mode: 'local' } as never)
})

afterEach(() => {
  cleanup()
  setConnection(null)
})

describe('Portal composer queued preview (HADESK-1478)', () => {
  it('keeps an automatic-only queue out of the card', () => {
    const { container } = render(<Harness queuedPrompts={[queued('kanban wake-up', true)]} />)

    expect(container.querySelector('[data-slot="portal-composer-queued"]')).toBeNull()
  })

  it('previews the user entry behind an automatic one, never the wake-up', () => {
    const { container } = render(
      <Harness queuedPrompts={[queued('kanban wake-up', true), queued('ship it')]} />
    )
    const row = container.querySelector('[data-slot="portal-composer-queued"]')

    expect(row?.textContent).toContain('ship it')
    expect(container.textContent).not.toContain('kanban wake-up')
  })

  it('still previews a user-only queue', () => {
    const { container } = render(<Harness queuedPrompts={[queued('ship it')]} />)
    const row = container.querySelector('[data-slot="portal-composer-queued"]')

    expect(row?.textContent).toContain('Queued · sends when this run finishes')
    expect(row?.textContent).toContain('ship it')
  })
})
