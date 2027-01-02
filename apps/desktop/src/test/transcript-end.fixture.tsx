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
import '@/app/discovery/discovery.css'

import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { atom } from 'nanostores'
import type { CSSProperties, ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { composerShowsEmpty, useShowChatBar } from '@/app/chat/chat-surface-state'
import { ChatBar } from '@/app/chat/composer'
import { FloatingComposerSurface } from '@/app/chat/composer/floating-surface'
import { claimFloatingComposer } from '@/app/chat/composer/floating-target'
import { ComposerScopeProvider, ComposerSurfaceProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import type { ChatBarState } from '@/app/chat/composer/types'
import { useChatPageAttributes } from '@/app/chat/landing'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { HeldExchange } from '@/app/discovery/held-exchange'
import { Thread } from '@/components/assistant-ui/thread'
import { ComposerSlot } from '@/components/free-tier/trial-ended'
import { PaneGroupContext, PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { $backdrop } from '@/store/backdrop'
import { $composerPopoutGesturesEnabled, setComposerPoppedOut } from '@/store/composer-popout'
import { enqueueQueuedPrompt } from '@/store/composer-queue'
import { $freeTierNotices } from '@/store/free-tier-notices'
import { holdPrompt } from '@/store/held-prompt'
import { $shellChoice } from '@/store/shell-variant'
import { $visitorAccess } from '@/store/visitor-access'
import { recordVoiceSpokenLine, VOICE_CALL_TURN, voiceTurnKey } from '@/store/voice-spoken-lines'

const params = new URLSearchParams(window.location.search)
const place = params.get('place') ?? 'docked'
const classic = place === 'classic'
const root = document.documentElement

$shellChoice.set(!classic)
root.dataset.shell = classic ? 'classic' : 'portal'
root.dataset.artworkLight = params.get('page') === 'artwork' ? 'ascend' : 'none'
$backdrop.set(params.get('page') === 'backdrop')

if (place === 'popped-out') {
  $composerPopoutGesturesEnabled.set(true)
  setComposerPoppedOut(true)
}

if (place === 'trial-ended') {
  $freeTierNotices.set([{ id: 'ended', placement: 'limit_card', title: 'Your trial has ended' }])
}

// `?box=tall`: a box grown well past one line.
if (place === 'status-line' || params.get('box') === 'tall') {
  const height = place === 'status-line' ? 24 : 260
  registry.register({ area: 'composer.top', id: 'test:status', render: () => <div style={{ height }}>82% left</div> })
}

if (place === 'tray') {
  enqueueQueuedPrompt('a', { attachments: [], text: 'And book the hotel' })
  enqueueQueuedPrompt('a', { attachments: [], text: 'Then the train' })
}

// A chat with no messages yet: truly empty, or with text of its own to scroll.
const noMessages = place === 'empty' || place === 'held' || place === 'voice-call'
const LINES = Array.from(
  { length: 60 },
  (_, line) => `Last line ${line} gjpqy walks the old town and eats by the river`
)

if (place === 'held') {
  $visitorAccess.set({ kind: 'sign_up_required', signUpUrl: 'https://portal.example/sign-up' })
  holdPrompt(LINES.join('\n'))
}

if (place === 'voice-call') {
  LINES.forEach((line, at) => recordVoiceSpokenLine(voiceTurnKey('a', VOICE_CALL_TURN), line, 'work', { at }))
}

const state: ChatBarState = {
  model: { canSwitch: true, model: 'hermes-4-70b', provider: 'nous' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: true }
}

const messages: ThreadMessageLike[] = Array.from({ length: noMessages ? 0 : 6 }, (_, turn): ThreadMessageLike[] => [
  { content: `Question ${turn}`, id: `u${turn}`, role: 'user' },
  {
    content: `${`Walk the old town, then eat by the river. `.repeat(12)}\n\nLast line ${turn} gjpqy`,
    id: `a${turn}`,
    role: 'assistant',
    status: { reason: 'stop', type: 'complete' }
  }
]).flat()

/** The window's own new chat, where a held message shows. */
const HERE = { primary: true, routed: false }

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
                {...useChatPageAttributes(false, composerShowsEmpty(noMessages, false, false), HERE)}
                data-chat-surface=""
                data-composer-surface-id={id}
              >
                <div
                  className="relative min-h-0 max-w-full flex-1 overflow-hidden contain-[style]"
                  data-slot="composer-bounds"
                >
                  <Thread clampToComposer={showChatBar} sessionId={id} sessionKey={id} />
                  <HeldExchange {...HERE} />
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

const stage = document.getElementById('root')!

// The page as the shell paints it (portal-shell.css): the canvas under the stage's veil.
if (!classic) {
  stage.style.background =
    'var(--artwork-stage-noise), linear-gradient(var(--artwork-veil)), var(--portal-surface-canvas)'
}

createRoot(stage).render(
  <MemoryRouter>
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $transcriptStoredId: atom('a') }}>
        <Places />
      </SessionViewProvider>
    </I18nProvider>
  </MemoryRouter>
)

if (place === 'popped-out') {
  setTimeout(() => claimFloatingComposer('a'), 500)
}
