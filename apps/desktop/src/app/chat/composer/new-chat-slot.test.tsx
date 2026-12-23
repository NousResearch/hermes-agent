import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $openNewSessionTile } from '@/app/chat/new-session-tab'
import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { markSessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n/context'
import type { ChatMessage } from '@/lib/chat-messages'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { mainComposerScope, rotateFreshDraftKey, takeSessionDraft } from '@/store/composer'
import { $fleetRoster } from '@/store/fleet-roster'
import { $pendingPortalProjectForNewChat, $portalAgentProjects } from '@/store/portal-projects'
import * as profile from '@/store/profile'
import { $freshDraftKey } from '@/store/session'
import { $sessionTiles, saveTiles } from '@/store/session-states'

import { COMPOSER_AREAS, type ComposerNewChatProps } from './contrib'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

const chatBarState: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

const agentRow = (name: string) => ({
  connectionId: 'local',
  connectionKind: 'local',
  connectionLabel: 'Mac',
  profile: name,
  targetProfile: name
})

const agentId = (name: string) => JSON.stringify(['local', name])
let controls: ComposerNewChatProps | null
let dispose: () => void

beforeEach(() => {
  controls = null
  $fleetRoster.set({
    agents: [agentRow('default'), agentRow('coder')],
    primaryConnectionId: 'local',
    sources: [{ connectionId: 'local', kind: 'local', label: 'Mac', reachable: true }]
  } as unknown as ReturnType<typeof $fleetRoster.get>)
  $portalAgentProjects.set({
    [agentSidebarKey({ connectionId: 'local', profile: 'coder' })]: {
      projects: [{ createdAt: 1, id: 'notes', name: 'Notes' }],
      sessionProject: {}
    }
  })
  // The activation needs a gateway; the draft reset it asks for is played by the test.
  vi.spyOn(profile, 'newSessionInAgent').mockImplementation(route => void profile.pinNewChatRoute(route))
  dispose = registry.register({
    area: COMPOSER_AREAS.newChat,
    data: {
      render: (props: ComposerNewChatProps) => {
        controls = props

        return <span>destination</span>
      }
    },
    id: 'destination'
  })
})

afterEach(() => {
  cleanup()
  dispose()
  vi.restoreAllMocks()
  $fleetRoster.set(null)
  $portalAgentProjects.set({})
  $pendingPortalProjectForNewChat.set(null)
  $openNewSessionTile.set(null)
  profile.$activeGatewayProfile.set('default')
  saveTiles([])
  profile.$newChatRoute.set(null)
  profile.$newChatProfile.set(null)
  mainComposerScope.clear()
  localStorage.clear()
})

function Composer({ storedId, view }: { storedId?: string; view: SessionView }) {
  const freshDraftKey = useStore($freshDraftKey)

  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <SessionViewProvider value={view}>
            <ComposerScopeProvider
              value={storedId ? { ...MAIN_COMPOSER_SCOPE, target: `tile:${storedId}` } : MAIN_COMPOSER_SCOPE}
            >
              <ChatBar
                busy={false}
                disabled={false}
                freshDraftKey={storedId ? undefined : freshDraftKey}
                gateway={null}
                onCancel={vi.fn()}
                onSubmit={vi.fn(async () => true)}
                queueSessionKey={storedId ?? null}
                sessionId={storedId ? 'runtime' : null}
                state={chatBarState}
              />
            </ComposerScopeProvider>
          </SessionViewProvider>
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function type(text: string) {
  const editor = screen.getByRole('textbox')
  editor.textContent = text
  fireEvent.input(editor)
}

function tabView(storedId: string) {
  const $messages = atom<ChatMessage[]>([])
  const $messagesEmpty = atom(true)

  const view: SessionView = {
    ...PRIMARY_SESSION_VIEW,
    $busy: atom(false),
    $messages,
    $messagesEmpty,
    $runtimeId: atom<null | string>('runtime'),
    $storedId: atom<null | string>(storedId),
    kind: 'tile'
  }

  return { $messagesEmpty, view }
}

it('moves an unsent draft to a project of another agent and keeps what was typed since', () => {
  render(<Composer view={PRIMARY_SESSION_VIEW} />)
  expect(controls).toMatchObject({ agentId: agentId('default'), projectId: null })

  type('review the')
  act(() => controls!.move(agentId('coder'), 'notes'))
  type('review the plan')
  act(() => void rotateFreshDraftKey())

  expect(controls).toMatchObject({ agentId: agentId('coder'), projectId: 'notes' })
  expect(screen.getByRole('textbox').textContent).toBe('review the plan')

  // The hand-over is spent: the next New chat starts empty.
  act(() => void rotateFreshDraftKey())
  expect(screen.getByRole('textbox').textContent).toBe('')
})

it('replaces an unsent tab in its own slot, unless it was sent while the new one was created', async () => {
  const open = vi.fn()
  $openNewSessionTile.set(open)

  for (const [storedId, sent] of [
    ['quiet', false],
    ['sent', true]
  ] as const) {
    const { $messagesEmpty, view } = tabView(storedId)
    const created = Promise.withResolvers<void>()
    open.mockReset().mockReturnValue(created.promise)
    markSessionCreatedThisRun(storedId)
    saveTiles([{ ownerRoute: { connectionId: 'local', profile: 'default' }, storedSessionId: storedId }])
    render(<Composer storedId={storedId} view={view} />)
    type('hello')

    act(() => controls!.move(agentId('coder')))
    expect(controls!.pending).toBe(true)
    act(() => controls!.move(agentId('coder'), 'notes'))
    expect(open).toHaveBeenCalledTimes(1)

    const target = open.mock.calls[0][1]
    expect(target).toMatchObject({
      anchor: `session-tile:${storedId}`,
      before: `session-tile:${storedId}`,
      listed: false,
      route: { connectionId: 'local', profile: 'coder' }
    })

    await act(async () => {
      $messagesEmpty.set(!sent)
      target.onCreated(`${storedId}-next`)
      // Opening another agent's chat swaps the visible tab list before the old tab is dropped.
      profile.$activeGatewayProfile.set('coder')
      created.resolve()
    })
    act(() => profile.$activeGatewayProfile.set('default'))

    expect(takeSessionDraft(`${storedId}-next`).text).toBe(sent ? '' : 'hello')
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(sent ? [storedId] : [])
    cleanup()
  }
})

it('stays out of a stored chat whose messages have not loaded', () => {
  render(<Composer storedId="old-chat" view={tabView('old-chat').view} />)
  expect(screen.queryByText('destination')).toBeNull()
})
