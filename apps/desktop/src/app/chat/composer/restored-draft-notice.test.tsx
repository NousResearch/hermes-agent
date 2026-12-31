import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { agentKey } from '@/store/agent-key'
import {
  $freshDraftKey,
  announceGoneSessionDraft,
  clearSessionDraft,
  mainComposerScope,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { $newChatRoute } from '@/store/profile'
import { $connection } from '@/store/session'
import { dropTilesForProfile, migrateTilesForProfile } from '@/store/session-states'

import { composerPlainText } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const STUDIO = { connectionId: 'studio', profile: 'default' }
const LOCAL = { connectionId: 'local', profile: 'default' }

afterEach(() => {
  cleanup()
  $newChatRoute.set(null)
  $connection.set(null)
  clearSessionDraft('session-gone')
  clearSessionDraft(null)
  mainComposerScope.clear()
})

const chatBarState: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ storedSessionId }: { storedSessionId: null | string }) {
  const freshDraftKey = useStore($freshDraftKey)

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
          <ChatBar
            busy={false}
            disabled={false}
            freshDraftKey={freshDraftKey}
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={async () => true}
            queueSessionKey={storedSessionId}
            sessionId={null}
            state={chatBarState}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

const openNewChat = (agent: typeof LOCAL) =>
  act(() => {
    $newChatRoute.set(agent)
    rotateFreshDraftKey()
  })

const connect = () => $connection.set({ connectionId: 'local' } as never)

const typed = () => composerPlainText(screen.getByRole('textbox'))

/** Unsent text in a chat that turns out to be gone, then the new chat the app opens instead. The composer is a new one
 *  when the gone chat had none on screen: after a relaunch, a chat behind another tab mounts nothing. */
function openGoneChat(composer: 'new' | 'same') {
  stashSessionDraft('session-gone', 'my unsent words', [])
  const view = render(<Harness storedSessionId="session-gone" />)
  expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()

  if (composer === 'new') {
    view.unmount()
    announceGoneSessionDraft('session-gone')
    render(<Harness storedSessionId={null} />)
  } else {
    announceGoneSessionDraft('session-gone')
    view.rerender(<Harness storedSessionId={null} />)
  }

  expect(typed()).toBe('my unsent words')
  expect(screen.getByText(en.composer.restoredDraftNotice)).toBeTruthy()
}

it.each(['same', 'new'] as const)(
  'a new chat in the %s composer shows the unsent text of a gone chat once, says so and can undo it (#179235)',
  composer => {
    openGoneChat(composer)

    fireEvent.click(screen.getByRole('button', { name: en.composer.restoredDraftUndo }))
    expect(typed()).toBe('')
    expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()
    expect(takeSessionDraft('session-gone').text).toBe('my unsent words')

    cleanup()
    render(<Harness storedSessionId={null} />)
    expect(typed()).toBe('')
    expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()
  }
)

it('the next new chat starts empty and without the notice (#179235)', () => {
  openGoneChat('same')

  act(() => void rotateFreshDraftKey())
  expect(typed()).toBe('')
  expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()
})

it("unsent text of one agent's gone chat never enters another agent's new chat, and comes back in its own (#179235)", () => {
  // The deleted Studio chat's link, opened while new chats go to the agent on this machine.
  $newChatRoute.set(LOCAL)
  stashSessionDraft('session-gone', 'a note for Studio', [])
  const view = render(<Harness storedSessionId="session-gone" />)
  announceGoneSessionDraft('session-gone', agentKey(STUDIO))
  act(() => void rotateFreshDraftKey())
  view.rerender(<Harness storedSessionId={null} />)
  expect(typed()).toBe('')
  expect(screen.queryByText(en.composer.restoredDraftNotice)).toBeNull()

  openNewChat(STUDIO)
  expect(typed()).toBe('a note for Studio')
  expect(screen.getByText(en.composer.restoredDraftNotice)).toBeTruthy()

  // The open new chat is re-pointed: untouched text leaves with its agent.
  act(connect)
  act(() => $newChatRoute.set(LOCAL))
  expect(typed()).toBe('')
  openNewChat(LOCAL)
  expect(typed()).toBe('')

  openNewChat(STUDIO)
  expect(typed()).toBe('a note for Studio')
  openNewChat(STUDIO)
  expect(typed()).toBe('')
})

it('restored text keeps its agent after the notice is closed, a relaunch and a rename (#179235)', async () => {
  const work = { connectionId: 'local', profile: 'work' }
  const renamed = { connectionId: 'local', profile: 'renamed' }
  stashSessionDraft('session-gone', 'a note for Work', [])
  announceGoneSessionDraft('session-gone', agentKey(work))
  $newChatRoute.set(work)
  const view = render(<Harness storedSessionId={null} />)
  expect(typed()).toBe('a note for Work')
  fireEvent.click(screen.getByRole('button', { name: en.common.close }))
  view.unmount()

  // Relaunched: the new chat's agent is a guess until the window connects, then it is another one.
  $newChatRoute.set(LOCAL)
  render(<Harness storedSessionId={null} />)
  expect(typed()).toBe('a note for Work')
  act(connect)
  expect(typed()).toBe('')

  await act(() => migrateTilesForProfile('work', 'renamed'))
  openNewChat(renamed)
  expect(typed()).toBe('a note for Work')

  // A deleted agent's waiting text goes with it.
  act(() => $newChatRoute.set(LOCAL))
  expect(typed()).toBe('')
  act(() => dropTilesForProfile('renamed'))
  openNewChat(renamed)
  expect(typed()).toBe('')
})
