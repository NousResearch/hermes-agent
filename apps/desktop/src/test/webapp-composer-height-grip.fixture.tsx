// The production stylesheets the app loads before a chat renders, in its order: main.tsx, then
// contrib/controller.tsx. The transcript and the composer bring their own (thread/redesign.css,
// redesign/portal-composer*.css, status-stack/drawer.css).
import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-artwork.css'
import '@/app/redesign/portal-typography.css'
import '@/app/redesign/portal-layout.css'
import '@/app/redesign/portal-shell.css'
import '@/app/redesign/portal-controls.css'
import '@/app/redesign/portal-floating.css'
import '@/app/redesign/portal-pages.css'

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { ChatBar } from '@/app/chat/composer'
import type { ChatBarState } from '@/app/chat/composer/types'
import { Thread } from '@/components/assistant-ui/thread'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'

/** A real chat surface (app/chat/index.tsx's frame) holding the real transcript and the real
 *  ChatBar, so the spec sees what the app paints. `?landing=1` marks the new-chat landing.
 *  Preferences come from localStorage, as in the app. */
$shellChoice.set(true)
installShellAttribute()
document.documentElement.classList.add('dark')

const params = new URLSearchParams(window.location.search)
const landing = params.get('landing') === '1'
const createdAt = new Date('2026-12-01T00:00:00.000Z')

const PROMPT = Array.from(
  { length: 8 },
  (_, index) => `Prompt line ${index + 1}: a long instruction the clamp should cut after a few lines.`
).join('\n')

const REPLY = Array.from(
  { length: 80 },
  (_, index) => `Reply paragraph ${index + 1}: enough text to scroll the transcript well past one screen.`
).join('\n\n')

const MESSAGES: ThreadMessage[] = [
  {
    attachments: [],
    content: [{ text: PROMPT, type: 'text' }],
    createdAt,
    id: 'user-1',
    metadata: { custom: {} },
    role: 'user'
  } as unknown as ThreadMessage,
  {
    content: [{ text: REPLY, type: 'text' }],
    createdAt,
    id: 'assistant-1',
    metadata: { custom: {}, steps: [], unstable_annotations: [], unstable_data: [], unstable_state: null },
    role: 'assistant',
    status: { reason: 'stop', type: 'complete' }
  } as unknown as ThreadMessage
]

const STATE: ChatBarState = {
  model: { canSwitch: false, model: 'test-model', provider: 'test' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: true }
}

function Surface() {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages: landing ? [] : MESSAGES, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <div
        className="relative isolate flex h-full min-w-0 flex-col overflow-hidden bg-(--ui-chat-surface-background)"
        data-chat-landing={landing}
        data-chat-surface=""
      >
        <div
          className="relative min-h-0 max-w-full flex-1 overflow-hidden contain-[layout_paint]"
          data-slot="composer-bounds"
        >
          <Thread clampToComposer sessionId="controls" sessionKey="controls" />
        </div>
        <ChatBar
          busy={false}
          disabled={false}
          gateway={null}
          onCancel={() => undefined}
          onSubmit={async () => true}
          sessionId="controls"
          state={STATE}
        />
      </div>
    </AssistantRuntimeProvider>
  )
}

createRoot(document.getElementById('root')!).render(
  <MemoryRouter>
    <I18nProvider configClient={null} initialLocale="en">
      <RootTooltipProvider>
        <Surface />
      </RootTooltipProvider>
    </I18nProvider>
  </MemoryRouter>
)
