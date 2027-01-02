// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ModelPill } from '@/app/chat/composer/model-pill'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { useModelControls } from '@/app/session/hooks/use-model-controls'
import { desktopSessionCreateParams } from '@/app/session/hooks/use-session-actions/session-create-request'
import { useSessionStateCache } from '@/app/session/hooks/use-session-state-cache'
import { createClientSessionState } from '@/lib/chat-runtime'
import { queryClient } from '@/lib/query-client'
import { setComposerReasoningEffort } from '@/store/composer-reasoning-effort'
import { composerSpeed } from '@/store/composer-speed'
import { $connectionSockets } from '@/store/connection-sockets'
import { $modelPresets, applyModelPreset, setModelPreset } from '@/store/model-presets'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $connection,
  $currentReasoningEffort,
  $gatewayState,
  getComposerModelSelection,
  restoreComposerModelSelection,
  setAwaitingResponse,
  setBusy,
  setComposerSelectionOwner,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentProvider,
  setMessages,
  setSessions
} from '@/store/session'
import {
  $sessionStates,
  clearAllSessionStates,
  publishSessionState,
  type SessionTileDelegate,
  setSessionTileDelegate
} from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { SettingDirective } from './setting-directive'
import { TranscriptOwnerContext } from './transcript-owner-context'

const sent: { connectionId: null | string; method: string; params: Record<string, unknown>; profile: string }[] = []
const switches = () => sent.filter(call => call.method === 'config.set' && call.params.key === 'model')
const confirm = vi.hoisted(() => vi.fn())
let guarded = false
let refused = ''
let held = false
const release: ((error: Error) => void)[] = []

vi.mock('@/store/confirm', () => ({ confirm }))
vi.mock('@/store/profile', async original => ({
  ...(await original<object>()),
  ensureGatewayProfile: async () => {}
}))
vi.mock('@/store/gateway', async original => ({
  ...(await original<object>()),
  requestGatewayForAgent: async (
    connectionId: string,
    profile: string,
    method: string,
    params: Record<string, unknown>
  ) => {
    sent.push({ connectionId, method, params, profile })

    if (method === 'model.options') {
      return {
        model: 'big-one',
        provider: 'acme',
        providers: [
          {
            capabilities: { 'big-one': { fast: true, reasoning: true }, 'small-one': { fast: true, reasoning: true } },
            models: ['big-one', 'small-one'],
            name: 'Acme',
            slug: 'acme'
          }
        ]
      }
    }

    if (held) {
      return new Promise((_resolve, reject) => release.push(reject))
    }

    if (refused === params.key) {
      throw new Error('refused')
    }

    if (params.key !== 'model') {
      return { value: params.value }
    }

    return guarded
      ? { confirm_message: 'costs more', confirm_required: true }
      : { model: String(params.value).split(' ')[0], provider: 'acme' }
  }
}))

const row = (connection_id: string, profile: string) =>
  ({ connection_id, id: 'shared', profile, title: 'shared' }) as unknown as SessionInfo

const reply = (
  key = 'model',
  given?: null,
  runtimeId: null | string = 'rt-mini',
  messageId = 'stream',
  twice = false
) => (
  <QueryClientProvider client={queryClient} key={messageId}>
    <SessionViewProvider
      value={{ ...PRIMARY_SESSION_VIEW, $runtimeId: atom(runtimeId), $transcriptStoredId: atom('shared') }}
    >
      <TranscriptOwnerContext value={given}>
        <SettingDirective attrs={{ key, model: 'made-up-model' }} />
        {twice && <SettingDirective attrs={{ key }} />}
      </TranscriptOwnerContext>
    </SessionViewProvider>
  </QueryClientProvider>
)

const draw = (...args: Parameters<typeof reply>) => render(reply(...args))

const button = () => screen.queryByRole('button', { name: /Choose a model for this chat/ })

async function pick(name: string) {
  fireEvent.keyDown(button()!, { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: new RegExp(name) }))
}

describe('the chat model button', () => {
  beforeEach(() => {
    sent.length = 0
    guarded = false
    refused = ''
    held = false
    confirm.mockReset().mockResolvedValue(false)
    Element.prototype.scrollIntoView = () => {}
    queryClient.clear()
    clearAllSessionStates()
    $shellChoice.set(true)
    $gatewayState.set('open')
    $connectionSockets.set({ mini: 'open' })
    // Two machines hold this chat id; the copy on screen runs on the second one, in the MAIN pane.
    setSessions([row('local', 'home'), row('mini', 'research')])
    publishSessionState('rt-mini', {
      ...createClientSessionState('shared'),
      model: 'big-one',
      owner: { connectionId: 'mini', profile: 'research' },
      provider: 'acme'
    })
    $activeSessionId.set('rt-mini')
    setSessionTileDelegate({
      updateSession: (id: string, update: (state: object) => object) => {
        const next = update($sessionStates.get()[id]) as never
        $sessionStates.set({ ...$sessionStates.get(), [id]: next })

        return next
      }
    } as unknown as SessionTileDelegate)
    setComposerSelectionOwner('local', 'home')
    setCurrentModel('my-usual')
    setCurrentProvider('acme')
    setCurrentModelSource('manual')
  })

  afterEach(() => {
    cleanup()
    $activeSessionId.set(null)
    $connection.set(null)
    $activeGatewayProfile.set('default')
  })

  it('switches the chat that holds the text on its own machine, only on a pick, and nothing that outlives it', async () => {
    const { rerender } = draw()
    expect(button()!.textContent).toContain('Big One')
    expect(globalThis.document.body.textContent).not.toContain('made-up-model')
    expect(sent).toEqual([])

    guarded = true
    await pick('Small One')
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1))
    // Declined: asked once, nothing resent, and the button is back on the real model.
    await waitFor(() => expect(button()!.textContent).toContain('Big One'))
    expect(switches()).toHaveLength(1)

    guarded = false
    await pick('Small One')
    await waitFor(() => expect(switches()).toHaveLength(2))
    await waitFor(() => expect(button()!.textContent).toContain('Small One'))

    for (const { connectionId, params, profile } of switches()) {
      expect({ connectionId, profile }).toEqual({ connectionId: 'mini', profile: 'research' })
      expect(params).toMatchObject({ session_id: 'rt-mini', value: 'small-one --provider acme --session' })
    }

    // The finished reply is redrawn under its saved id: a list opened just before stays open.
    rerender(reply('model', undefined, 'rt-mini', 'stream', true))
    const states = () => screen.getAllByText('Choose a model for this chat').map(el => el.getAttribute('data-state'))
    fireEvent.keyDown(screen.getAllByText('Choose a model for this chat')[1]!, { key: 'Enter' })
    await screen.findByRole('menu')
    rerender(reply('model', undefined, 'rt-mini', 'saved', true))
    await waitFor(() => expect(states()).toEqual(['closed', 'open']))
    // Its machine goes away while the window's own gateway stays up: like the message box, it takes no pick.
    act(() => $connectionSockets.set({ mini: 'closed' }))
    expect(states()).toEqual(['closed', 'closed'])
    expect(screen.getAllByText<HTMLButtonElement>('Choose a model for this chat').every(el => el.disabled)).toBe(true)

    // What the next new chat starts with.
    expect(getComposerModelSelection()).toEqual({ model: 'my-usual', provider: 'acme', source: 'manual' })
  })

  it('leaves the effort, speed and per-model settings of every other chat alone, however a pick or edit ends', async () => {
    const { result } = renderHook(() =>
      useSessionStateCache({
        activeSessionId: 'rt-mini',
        busyRef: useRef(false),
        selectedStoredSessionId: 'shared',
        setAwaitingResponse,
        setBusy,
        setMessages
      })
    )

    const live = () => $sessionStates.get()['rt-mini']!
    const settled = (effort: string) => waitFor(() => expect(live().reasoningEffort).toBe(effort))

    setSessionTileDelegate({ updateSession: result.current.updateSessionState } as unknown as SessionTileDelegate)
    setComposerReasoningEffort('high')
    composerSpeed.set('priority')
    setModelPreset('acme', 'small-one', { effort: 'low', serviceTier: 'normal' })
    const presets = $modelPresets.get()

    // Everything a later chat reads: what New chat sends, and what picking a model anywhere applies.
    const othersUnchanged = async () => {
      expect($modelPresets.get()).toEqual(presets)
      $activeSessionId.set(null)
      restoreComposerModelSelection()
      expect(await desktopSessionCreateParams('', null, 'home')).toMatchObject({
        fast: true,
        model: 'my-usual',
        reasoning_effort: 'high'
      })
      $activeSessionId.set('rt-mini')
    }

    // Opening the chat shows its own effort and speed; showing them is not a pick.
    act(() => {
      result.current.updateSessionState(
        'rt-mini',
        state => ({ ...state, ...live(), fast: false, reasoningEffort: 'medium', serviceTier: 'normal' }),
        'shared'
      )
    })
    expect($currentReasoningEffort.get()).toBe('medium')
    await othersUnchanged()
    draw()

    guarded = true
    await pick('Small One')
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1))
    await othersUnchanged()

    guarded = false
    refused = 'model'
    await pick('Small One')
    await waitFor(() => expect(switches()).toHaveLength(2))
    await waitFor(() => expect(button()!.textContent).toContain('Big One'))
    await othersUnchanged()

    // Accepted, but the effort that goes with it is refused and rolled back; then all of it applies.
    refused = 'reasoning'
    await pick('Small One')
    await waitFor(() => expect(sent.map(call => call.params.key)).toContain('reasoning'))
    await settled('medium')
    await othersUnchanged()

    refused = ''
    await pick('Big One')
    await waitFor(() => expect(live().model).toBe('big-one'))
    await pick('Small One')
    await settled('low')
    await othersUnchanged()

    // An edit reaches this chat only. Other rows offer none: they could only change other chats.
    fireEvent.keyDown(button()!, { key: 'Enter' })
    const current = (await screen.findAllByRole('menuitem')).find(item => item.textContent?.includes('Small One'))!
    const other = screen.getAllByRole('menuitem').find(item => item.textContent?.includes('Big One'))!
    expect(other.getAttribute('aria-haspopup')).toBeNull()
    fireEvent.keyDown(current, { key: 'ArrowRight' })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: 'High' }))
    await settled('high')
    await othersUnchanged()
  })

  it('and the message box never change one chat at once: each list waits for the other to be answered', async () => {
    // The connection's name for this agent differs from the profile the machine itself serves.
    const route = { connectionId: 'mini', profile: 'mini-research', targetProfile: 'research' }
    $connection.set({ ...$connection.get(), connectionId: 'mini' } as never)
    $activeGatewayProfile.set('mini-research')
    publishSessionState('rt-mini', { ...$sessionStates.get()['rt-mini']!, owner: route })
    const refuse: ((error: Error) => void)[] = []

    const { result } = renderHook(() =>
      useModelControls({
        cacheOwnerConnectionId: 'mini',
        cacheProfile: 'mini-research',
        queryClient,
        requestGateway: () => new Promise((_resolve, reject) => refuse.push(reject))
      })
    )

    const box = (model: string) => void result.current.selectModel({ model, provider: 'acme', sessionId: 'rt-mini' })
    const model = () => $sessionStates.get()['rt-mini']!.model
    draw()
    render(
      <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $runtimeId: atom('rt-mini') }}>
        <ModelPill
          disabled={false}
          model={{ model: 'big-one', modelMenuContent: <p>box list</p>, provider: 'acme' } as never}
        />
      </SessionViewProvider>
    )

    // Button first: the message box's list stays shut until the pick is answered.
    const openBox = () => fireEvent.keyDown(screen.getByTestId('model-pill'), { key: 'Enter' })
    held = true
    await pick('Small One')
    await waitFor(() => expect(switches()).toHaveLength(1))
    openBox()
    expect(screen.queryByText('box list')).toBeNull()
    await act(async () => release.shift()!(new Error('late')))
    openBox()
    await screen.findByText('box list')
    act(() => box('newer'))
    expect(model()).toBe('newer')
    fireEvent.keyDown(screen.getByText('box list'), { key: 'Escape' })
    await waitFor(() => expect(screen.queryByText('box list')).toBeNull())

    // Message box, then button: its list stays shut until the first pick is answered, then works as ever.
    fireEvent.keyDown(button()!, { key: 'Enter' })
    expect(screen.queryByRole('menu')).toBeNull()
    await act(async () => refuse.shift()!(new Error('no')))
    expect(model()).toBe('big-one')

    // The same for a level: the shortcut beside an open list shuts it.
    fireEvent.keyDown(button()!, { key: 'Enter' })
    await screen.findByRole('menu')
    const level = Promise.withResolvers<never>()
    act(
      () =>
        void applyModelPreset(
          { effort: 'low' },
          { failMessage: '', request: () => level.promise, sessionId: 'rt-mini' }
        )
    )
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    await act(async () => level.reject(new Error('no')))
    held = false
    await pick('Small One')
    await waitFor(() => expect(model()).toBe('small-one'))
    expect(getComposerModelSelection()).toEqual({ model: 'my-usual', provider: 'acme', source: 'manual' })
  })

  it('is only the link to the saved default wherever the chat is not certain', () => {
    const isLink = () => {
      expect(button()).toBeNull()
      expect(screen.getByRole('button').textContent).toContain('Open in Settings')
      cleanup()
    }

    draw()
    expect(button()).toBeTruthy()
    // The default for every new chat keeps its way in beside the button.
    expect(screen.getByRole('button', { name: 'Change the default for new chats' })).toBeTruthy()
    cleanup()

    // A group room or a Kanban card, with this very chat still open in the main pane.
    draw('model', null)
    isLink()
    // Two machines hold the id and no running session says which one this is.
    draw('model', undefined, null)
    isLink()
    // Another model setting (the backup model, a guessed helper name) is never this button.
    draw('fallback_providers')
    isLink()
    draw('delegation.helper_model')
    isLink()
    // The classic shell names the page: its Settings cannot open another machine's agent.
    $shellChoice.set(false)
    draw()
    expect(globalThis.document.body.textContent).toBe('Model')
    expect(sent).toEqual([])
  })
})
