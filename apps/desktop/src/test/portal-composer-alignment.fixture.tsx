/**
 * The Portal composer in the real chat-stage container, for the single-row alignment journey
 * (webapp-composer-single-row-alignment.spec.ts). Classic never mounts this body; the shell choice
 * below puts the app in the redesign instead.
 *
 * `[data-chat-surface]` is what `stage.css` measures for the conversation column (`chat-stage`), so
 * the dock resolves the same card width the app does; the page sets `--chat-text-scale-relative` to
 * walk the chat-text presets. `onTranscribeAudio` lets the mic button start a real dictation.
 *
 * `?shell=classic` mounts the classic composer, `?stage=full` a chat as high as the page, and
 * `window.setFixtureModel(name)` switches the model.
 */

import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/components/assistant-ui/thread/redesign.css'
import '@/app/redesign/portal-composer.css'
import '@/app/redesign/portal-controls.css'
import '@/app/chat/stage.css'

import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { ChatBar } from '@/app/chat/composer'
import type { ChatBarState } from '@/app/chat/composer/types'
import { I18nProvider } from '@/i18n'
import { removeComposerAttachment } from '@/store/composer'
import { $shellChoice } from '@/store/shell-variant'

const params = new URLSearchParams(location.search)
const portal = params.get('shell') !== 'classic'
const fullStage = params.get('stage') === 'full'

if (portal) {
  document.documentElement.dataset.shell = 'portal'
}

document.documentElement.dataset.hermesDesktopHost = 'browser'

$shellChoice.set(portal)

const state: ChatBarState = {
  model: {
    canSwitch: true,
    model: 'deepseek-v4.1-flash',
    provider: 'deepseek',
    reasoningMenuContent: <div />,
    supportsReasoning: true
  },
  tools: { enabled: false, label: '' },
  voice: { enabled: true, active: false }
}

function Harness() {
  const [model, setModel] = useState(state.model.model)

  Object.assign(window, { setFixtureModel: setModel })

  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          {/* The composer dock is a fixed child of the stage; the pad keeps it off the viewport top. */}
          <div
            data-chat-surface=""
            style={{ position: 'relative', width: '100%', ...(fullStage ? { height: '100%' } : { paddingTop: '300px' }) }}
          >
            <ChatBar
              busy={false}
              disabled={false}
              gateway={null}
              onCancel={() => {}}
              onRemoveAttachment={removeComposerAttachment}
              onSubmit={async () => true}
              onTranscribeAudio={async () => ''}
              sessionId="portal-composer-alignment"
              state={{ ...state, model: { ...state.model, model } }}
            />
          </div>
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

const root = document.getElementById('root')!

root.style.height = '100%'

createRoot(root).render(<Harness />)
