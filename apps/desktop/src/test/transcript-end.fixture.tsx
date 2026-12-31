/**
 * The real transcript and message box in each place a chat is shown (`?place=`), for
 * webapp-transcript-end.spec.ts: whatever stands at the bottom, the last line can be read in full.
 */

import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/components/assistant-ui/thread/redesign.css'
import '@/app/redesign/portal-composer.css'
import '@/app/redesign/portal-controls.css'
import '@/app/redesign/portal-artwork.css'
import '@/app/redesign/portal-hud.css'
import '@/app/chat/stage.css'

import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import type { CSSProperties, ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { useShowChatBar } from '@/app/chat/chat-surface-state'
import { ChatBar } from '@/app/chat/composer'
import { FloatingComposerSurface } from '@/app/chat/composer/floating-surface'
import { claimFloatingComposer } from '@/app/chat/composer/floating-target'
import { ComposerScopeProvider, ComposerSurfaceProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import type { ChatBarState } from '@/app/chat/composer/types'
import { useChatPageAttributes } from '@/app/chat/landing'
import { Thread } from '@/components/assistant-ui/thread'
import { ComposerSlot } from '@/components/free-tier/trial-ended'
import { PaneGroupContext, PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { $backdrop } from '@/store/backdrop'
import { $composerPopoutGesturesEnabled, setComposerPoppedOut } from '@/store/composer-popout'
import { enqueueQueuedPrompt } from '@/store/composer-queue'
import { $freeTierNotices } from '@/store/free-tier-notices'
import { $shellChoice } from '@/store/shell-variant'

const params = new URLSearchParams(window.location.search)
const place = params.get('place') ?? 'docked'
const classic = place === 'classic'
const root = document.documentElement

$shellChoice.set(!classic)
root.dataset.shell = classic ? 'classic' : 'portal'
root.classList.add('dark')
root.dataset.artworkDark = params.get('page') === 'artwork' ? 'ascend' : 'none'
$backdrop.set(params.get('page') === 'backdrop')

if (place === 'popped-out') {
  $composerPopoutGesturesEnabled.set(true)
  setComposerPoppedOut(true)
}

if (place === 'trial-ended') {
  $freeTierNotices.set([{ id: 'ended', placement: 'limit_card', title: 'Your trial has ended' }])
}

if (place === 'status-line') {
  registry.register({ area: 'composer.top', id: 'test:status', render: () => <div style={{ height: 24 }}>82% left</div> })
}

if (place === 'tray') {
  enqueueQueuedPrompt('a', { attachments: [], text: 'And book the hotel' })
  enqueueQueuedPrompt('a', { attachments: [], text: 'Then the train' })
}

const state: ChatBarState = {
  model: { canSwitch: true, model: 'hermes-4-70b', provider: 'nous' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: true }
}

const messages: ThreadMessageLike[] = Array.from({ length: 6 }, (_, turn): ThreadMessageLike[] => [
  { content: `Question ${turn}`, id: `u${turn}`, role: 'user' },
  {
    content: `${`Walk the old town, then eat by the river. `.repeat(12)}\n\nLast line ${turn} gjpqy`,
    id: `a${turn}`,
    role: 'assistant',
    status: { reason: 'stop', type: 'complete' }
  }
]).flat()

function Chat({ id }: { id: string }) {
  const showChatBar = useShowChatBar({ resumeExhausted: false })

  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages,
    onNew: async () => {}
  })

  return (
    <PaneGroupContext value={id}>
      <PaneVisibleContext value={true}>
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, target: id }}>
          <ComposerSurfaceProvider value={id}>
            <AssistantRuntimeProvider runtime={runtime}>
              <div
                className="relative isolate flex h-full min-w-0 flex-1 flex-col overflow-hidden"
                {...useChatPageAttributes(false, false)}
                data-chat-surface=""
                data-composer-surface-id={id}
              >
                <div
                  className="relative min-h-0 max-w-full flex-1 overflow-hidden contain-[style]"
                  data-slot="composer-bounds"
                >
                  <Thread clampToComposer={showChatBar} sessionId={id} sessionKey={id} />
                </div>
                {showChatBar && (
                  <ComposerSlot empty={false} fallback={null}>
                    <FloatingComposerSurface>
                      <ChatBar
                        busy={place === 'tray'}
                        disabled={place === 'read-only'}
                        gateway={null}
                        onCancel={() => {}}
                        onSubmit={async () => true}
                        queueSessionKey={id}
                        sessionId={id}
                        state={state}
                      />
                    </FloatingComposerSurface>
                  </ComposerSlot>
                )}
              </div>
            </AssistantRuntimeProvider>
          </ComposerSurfaceProvider>
        </ComposerScopeProvider>
      </PaneVisibleContext>
    </PaneGroupContext>
  )
}

/** A group room scrolls its own transcript over an in-flow message box (canonical-group-workspace.tsx). */
function Room() {
  return (
    <section className="flex h-full min-w-0 flex-1 flex-col" data-room-surface="">
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4" data-room-transcript="" role="log">
        {Array.from({ length: 80 }, (_, line) => (
          <p key={line}>Last line {line} gjpqy</p>
        ))}
      </div>
      <div style={{ height: 60 }} />
    </section>
  )
}

function Places(): ReactNode {
  if (place === 'room') {
    return <Room />
  }

  if (place === 'hud') {
    return (
      // White text over another app's window; the band's height is what use-transcript-band publishes.
      <div
        className="flex h-full"
        data-hud-recent=""
        data-hud-shell=""
        style={{ '--hud-band-height': '320px', background: 'black' } as CSSProperties}
      >
        <Chat id="a" />
      </div>
    )
  }

  return (
    <div className="flex h-full">
      <Chat id="a" />
      {place === 'split' && <Chat id="b" />}
    </div>
  )
}

createRoot(document.getElementById('root')!).render(
  <MemoryRouter>
    <I18nProvider configClient={null} initialLocale="en">
      <Places />
    </I18nProvider>
  </MemoryRouter>
)

if (place === 'popped-out') {
  setTimeout(() => claimFloatingComposer('a'), 500)
}
