import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import {
  $freshDraftKey,
  $goneDraftKeys,
  clearSessionDraft,
  mainComposerScope,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { announceGoneSessionDraft, goneChatOwner, renameGoneDrafts } from '@/store/gone-drafts'
import { $newChatRoute, $profiles } from '@/store/profile'
import { dropProfileKeyedFamilies } from '@/store/profile-keyed-families'
import { $connection } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'

import { composerPlainText } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const STUDIO = { connectionId: 'studio', profile: 'default' }
const LOCAL = { connectionId: 'local', profile: 'default' }

beforeEach(() => {
  $connectionsRegistry.set({ connections: [{ id: 'local' }, { id: 'studio', kind: 'remote' }] } as never)
  $connection.set({ connectionId: 'local', mode: 'local' } as never)
})

afterEach(() => {
  cleanup()
  $goneDraftKeys.get().forEach(clearSessionDraft)
  clearSessionDraft('session-gone')
  clearSessionDraft(null)
  mainComposerScope.clear()
  $newChatRoute.set(null)
  $connection.set(null)
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  $profiles.set([])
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

const newChat = (agent: SessionOwnerRoute) =>
  act(() => {
    $newChatRoute.set(agent)
    rotateFreshDraftKey()
  })

const typed = () => composerPlainText(screen.getByRole('textbox'))
const offered = () => screen.queryByText(en.composer.unsentDraftNotice) !== null
const restore = () => fireEvent.click(screen.getByRole('button', { name: en.zones.restore }))
const report = { id: 'file:report', kind: 'file' as const, label: 'report.pdf' }

/** Unsent text in `owner`'s chat, which turns out to be gone while new chats go to `current`. */
function loseChat(owner: SessionOwnerRoute, current: SessionOwnerRoute) {
  $newChatRoute.set(current)
  stashSessionDraft('session-gone', 'my unsent words', [report])
  const view = render(<Harness storedSessionId="session-gone" />)
  expect(offered()).toBe(false)
  announceGoneSessionDraft('session-gone', owner)
  act(() => void rotateFreshDraftKey())
  view.rerender(<Harness storedSessionId={null} />)

  return view
}

it('a gone chat’s unsent message is offered once, and joins what the new chat already holds (#179235)', () => {
  const view = loseChat(LOCAL, LOCAL)
  expect(typed()).toBe('')
  expect(offered()).toBe(true)

  // Typed meanwhile: kept, and so is a file nothing has saved yet.
  view.unmount()
  stashSessionDraft(null, 'already typing', [])
  render(<Harness storedSessionId={null} />)
  act(() => mainComposerScope.add({ ...report, id: 'file:new', label: 'new.pdf' }))
  restore()
  expect(typed()).toBe('already typing\n\nmy unsent words')
  expect(mainComposerScope.$attachments.get().map(file => file.label)).toEqual(['new.pdf', 'report.pdf'])
  expect(takeSessionDraft(null).text).toBe('already typing\n\nmy unsent words')
  expect(offered()).toBe(false)

  newChat(LOCAL)
  expect(typed()).toBe('')
  expect(offered()).toBe(false)
})

it('only a new chat with the same agent is offered the message, wherever the window goes meanwhile (#179235)', () => {
  const view = loseChat(STUDIO, LOCAL)
  expect([typed(), offered()]).toEqual(['', false])

  newChat(STUDIO)
  expect([typed(), offered()]).toEqual(['', true])

  // The open new chat moves to another agent, directly or while an existing chat is on screen.
  act(() => $newChatRoute.set(LOCAL))
  expect([typed(), offered()]).toEqual(['', false])
  act(() => $newChatRoute.set(STUDIO))
  view.rerender(<Harness storedSessionId="session-other" />)
  expect(offered()).toBe(false)
  act(() => $newChatRoute.set(LOCAL))
  view.rerender(<Harness storedSessionId={null} />)
  expect([typed(), offered()]).toEqual(['', false])

  newChat(STUDIO)
  fireEvent.click(screen.getByRole('button', { name: en.composer.queueLostDiscard }))
  newChat(STUDIO)
  expect([typed(), offered()]).toEqual(['', false])
})

it('an alias, a rename and a delete are followed; an agent that cannot be named gets nothing (#179235)', () => {
  // The list that knows "research" is Studio's default agent loads after the chat was found gone.
  loseChat({ connectionId: 'studio', profile: 'research' }, STUDIO)
  expect(offered()).toBe(false)
  act(() => $fleetRoster.set({ agents: [{ ...STUDIO, profile: 'research', targetProfile: 'default' }] } as never))
  expect(offered()).toBe(true)

  act(() => renameGoneDrafts({ connectionId: 'local', from: 'research', to: 'other' }))
  expect(offered()).toBe(true)
  act(() => renameGoneDrafts({ connectionId: 'studio', from: 'research', to: 'work' }))
  expect(offered()).toBe(false)
  newChat({ connectionId: 'studio', profile: 'work' })
  expect(offered()).toBe(true)

  act(() => dropProfileKeyedFamilies('work', { connectionId: 'studio', profile: 'work' }))
  expect($goneDraftKeys.get()).toEqual([])

  // No record of the owner and more than one agent; then a remote machine that has no id.
  expect(goneChatOwner(undefined, undefined)).toBeNull()
  $connection.set({ mode: 'remote' } as never)
  expect(goneChatOwner(undefined, { profile: 'default' } as never)).toBeNull()
})
