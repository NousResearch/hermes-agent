import { AssistantRuntimeProvider, type ThreadMessageLike, useAui, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, renderHook, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $lastRoster } from '@/plugins/hermes-bots/data'
import {
  $agentStarters,
  agentStartersKey,
  hydrateAgentStarters,
  resetAgentStarters,
  setAgentStarters
} from '@/store/agent-starters'
import { dismissCheckIn, reopenCheckIn } from '@/store/check-in'
import { $fleetRoster } from '@/store/fleet-roster'
import { $guidanceLedger } from '@/store/guidance-ledger'
import { holdPrompt, takeHeldPrompt } from '@/store/held-prompt'
import { $launchRestore } from '@/store/launch-restore'
import { $portalAgentAvatars, setPortalAgentAvatar } from '@/store/portal-agent-avatar'
import { $newChatRoute, $profiles } from '@/store/profile'
import { $freshDraftKey, $freshDraftReady } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { $visitorAccess } from '@/store/visitor-access'
import { deferred } from '@/test/deferred'

import { useIntroUnlessHeld } from '../discovery/held-exchange'

import { ChatBar } from './composer'
import { RICH_INPUT_SLOT } from './composer/rich-editor'
import type { ChatBarState } from './composer/types'
import { useChatLanding, useComposerLanding, useLaunchDraft } from './landing'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

const originalBridge = window.hermesDesktop

afterEach(() => {
  cleanup()
  $guidanceLedger.set({})
  $newChatRoute.set(null)
  $lastRoster.set([])
  $fleetRoster.set(null)
  $profiles.set([])
  $portalAgentAvatars.set({})
  $shellChoice.set(null)
  dismissCheckIn()
  $guidanceLedger.set({})
  $visitorAccess.set({ kind: 'open' })
  resetAgentStarters()
  window.hermesDesktop = originalBridge
  vi.restoreAllMocks()
})

it('centers normal-shell drafts, preserving classic and onboarding', () => {
  $shellChoice.set(false)

  const { result, rerender } = renderHook(
    ({ draft, onboarding, setup }) => useChatLanding(draft, onboarding, setup, 'friendly', 3),
    { initialProps: { draft: true, onboarding: false, setup: false } }
  )

  expect(result.current.intro).toEqual({ personality: 'friendly', seed: 3 })
  act(() => $shellChoice.set(true))
  expect(result.current).toEqual({ centered: true, intro: undefined })
  rerender({ draft: true, onboarding: true, setup: false })
  expect(result.current.centered).toBe(false)
  rerender({ draft: true, onboarding: false, setup: true })
  expect(result.current.centered).toBe(false)
  rerender({ draft: false, onboarding: false, setup: false })
  expect(result.current).toEqual({ centered: false, intro: undefined })
})

it('gives the composer no ideas to point at while a held message takes the new chat’s landing', () => {
  $shellChoice.set(true)
  $visitorAccess.set({ kind: 'sign_up_required', signUpUrl: 'https://portal.example/sign-up' })

  // ChatView's chain: the held message decides the intro, the intro the landing, the landing what the
  // composer carries (and so whether its placeholder may promise ideas below it).
  const { result } = renderHook(() => {
    const introShown = useIntroUnlessHeld(true, { primary: true, routed: false })
    const landing = useChatLanding(introShown, false, false)

    return useComposerLanding(landing.centered, true, 'main', true).around
  })

  expect(result.current).toBeDefined()

  act(() => holdPrompt('Compare the top 5 standing desks'))
  expect(result.current).toBeUndefined()

  takeHeldPrompt()
  $visitorAccess.set({ kind: 'open' })
})

describe('what a launch shows before the gateway opens', () => {
  const launch = (isPrimary = true) =>
    renderHook(
      ({ chatOpen }) =>
        useLaunchDraft({
          activeSessionId: null,
          isPrimary,
          messagesEmpty: true,
          selectedSessionId: chatOpen ? 'chat' : null
        }),
      { initialProps: { chatOpen: false } }
    )

  beforeEach(() => $freshDraftReady.set(false))
  afterEach(() => $launchRestore.set('settled'))

  it('is the new chat from the first frame, and what the store says once a chat has been open', () => {
    const { rerender, result } = launch()
    expect(result.current).toEqual({ freshDraftReady: true, reopening: false })

    rerender({ chatOpen: true })
    rerender({ chatOpen: false })
    expect(result.current.freshDraftReady).toBe(false)
    act(() => $freshDraftReady.set(true))
    expect(result.current.freshDraftReady).toBe(true)
  })

  it('leaves a chat tile to the store', () => {
    $launchRestore.set('pending')
    const { result } = launch(false)
    expect(result.current).toEqual({ freshDraftReady: false, reopening: false })
    act(() => $freshDraftReady.set(true))
    expect(result.current.freshDraftReady).toBe(true)
  })

  it('is the last chat loading while the launch reopens it, never the new chat', () => {
    $launchRestore.set('pending')
    const { rerender, result } = launch()
    expect(result.current).toEqual({ freshDraftReady: false, reopening: true })

    // The gateway opened; the chat is not listed yet.
    act(() => $freshDraftReady.set(true))
    expect(result.current).toEqual({ freshDraftReady: false, reopening: true })
    rerender({ chatOpen: true })
    expect(result.current.reopening).toBe(false)
  })

  it('keeps the composer where the user started typing until they ask for a new chat', () => {
    $launchRestore.set('pending')
    const { result } = launch()
    act(() => {
      $freshDraftReady.set(true)
      $launchRestore.set('declined')
    })
    expect(result.current).toEqual({ freshDraftReady: false, reopening: false })

    act(() => $freshDraftKey.set(`${$freshDraftKey.get()}-next`))
    expect(result.current.freshDraftReady).toBe(true)
  })
})

it('lays the newcomer’s greeting above the redesign landing', () => {
  $shellChoice.set(true)
  $guidanceLedger.set({ renameSplash: 'not_applicable' })

  const { result } = renderHook(() => useComposerLanding(true, true, 'main', true))
  const around = result.current.around

  const { container } = render(<>{around?.above}</>)

  expect(container.querySelector('.discovery-landing-greeting')).toBeTruthy()
})

it('introduces the draft owner, even when another machine has the same profile', () => {
  $shellChoice.set(true)
  $guidanceLedger.set({ renameSplash: 'not_applicable' })
  $profiles.set([{ name: 'desk', display_name: 'Local Desk', description: 'Local notes' }] as never)
  $lastRoster.set([
    { connectionId: 'lab', name: 'desk', display_name: 'Research Desk', description: 'Checks your sources.' },
    { connectionId: 'lab', name: 'default', display_name: 'Hermes', description: 'General help' }
  ])
  setPortalAgentAvatar('desk', { index: 71 }, 'lab')
  $newChatRoute.set({ connectionId: 'lab', profile: 'desk' })
  const { result } = renderHook(() => useComposerLanding(true, true, 'main', true))
  const { container, getByRole, getByText } = render(<>{result.current.around?.above}</>)
  const heading = () => getByRole('heading', { level: 1 }).textContent

  expect(heading()).toBe('Research Desk')
  expect(getByText('Checks your sources.')).toBeTruthy()
  expect(container.querySelector('[data-slot="agent-orb"]')?.getAttribute('data-avatar-index')).toBe('71')

  act(() => $guidanceLedger.set({ renameSplash: 'not_applicable', finishedTaskChats: ['one'] }))
  act(() => $newChatRoute.set({ connectionId: 'local', profile: 'desk' }))
  expect(heading()).toBe('Local Desk')
  expect(getByText('Local notes')).toBeTruthy()

  for (const route of [
    { connectionId: 'other', profile: 'desk' },
    { connectionId: 'lab', profile: 'default' }
  ]) {
    act(() => $newChatRoute.set(route))
    expect(heading()).toBe('Welcome back.')
    expect(container.querySelector('[data-slot="agent-orb"]')).toBeNull()
  }
})

it('lays nothing on the landing in the classic shell', () => {
  $shellChoice.set(false)

  const { result } = renderHook(() => {
    const { centered } = useChatLanding(true, false, false)

    return useComposerLanding(centered, true, 'main', true)
  })

  expect(result.current.around).toBeUndefined()
})

const COACH_STARTERS = [
  { label: 'Weigh two options', prompt: 'Compare role A and role B.' },
  { label: 'Design a small test', prompt: 'What could I test this week?' }
]

function useEmptyRuntime() {
  return useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })
}

function BelowHarness({ gatewayOpen = true, primary = true }: { gatewayOpen?: boolean; primary?: boolean }) {
  const runtime = useEmptyRuntime()
  const { around } = useComposerLanding(true, primary, 'main', gatewayOpen)

  return <AssistantRuntimeProvider runtime={runtime}>{around?.below}</AssistantRuntimeProvider>
}

describe('agent landing starter pills', () => {
  it('shows pills for a Marketplace agent and hides them for default, check-in, sign-up, recalled, split pane, or other machines', () => {
    $shellChoice.set(true)
    setAgentStarters('local', 'coach', COACH_STARTERS)
    setAgentStarters('lab', 'coach', [{ label: 'Lab starter', prompt: 'Run lab probe.' }])
    $newChatRoute.set({ connectionId: 'local', profile: 'coach' })

    const { getByRole, queryByRole, rerender } = render(<BelowHarness />)
    expect(getByRole('button', { name: 'Weigh two options' }).getAttribute('aria-pressed')).toBe('false')
    expect(queryByRole('button', { name: 'Lab starter' })).toBeNull()

    // Same profile name on another machine shows only that machine's starters.
    act(() => $newChatRoute.set({ connectionId: 'lab', profile: 'coach' }))
    expect(getByRole('button', { name: 'Lab starter' })).toBeTruthy()
    expect(queryByRole('button', { name: 'Weigh two options' })).toBeNull()

    // Split panes (primary=false) render no landing starters.
    rerender(<BelowHarness primary={false} />)
    expect(queryByRole('button', { name: 'Lab starter' })).toBeNull()
    rerender(<BelowHarness primary />)

    // Default, check-in, sign-up required, and recalled hide starters.
    act(() => $newChatRoute.set({ connectionId: 'local', profile: 'coach' }))
    act(() => {
      dismissCheckIn()
      reopenCheckIn()
    })
    expect(queryByRole('group', { name: 'Conversation starters' })).toBeNull()
    act(() => {
      dismissCheckIn()
      $guidanceLedger.set({})
    })
    expect(getByRole('group', { name: 'Conversation starters' })).toBeTruthy()

    act(() => $visitorAccess.set({ kind: 'sign_up_required', signUpUrl: 'https://portal.example/sign-up' }))
    expect(queryByRole('group', { name: 'Conversation starters' })).toBeNull()
    act(() => $visitorAccess.set({ kind: 'open' }))

    act(() => $newChatRoute.set({ connectionId: 'local', profile: 'default' }))
    expect(queryByRole('group', { name: 'Conversation starters' })).toBeNull()

    act(() => $newChatRoute.set({ connectionId: 'local', profile: 'coach' }))
    act(() =>
      hydrateAgentStarters('local', [
        { id: 'decision-coach', name: 'coach', recalled: 'Withdrawn', starters: COACH_STARTERS }
      ])
    )
    expect(queryByRole('group', { name: 'Conversation starters' })).toBeNull()
  })

  it('fetches include_entries=false once for uncached distribution agents only when gatewayOpen is true', async () => {
    $shellChoice.set(true)
    const pending = deferred<{ installed: unknown[] }>()
    const api = vi.fn(() => pending.promise)
    window.hermesDesktop = { api } as unknown as Window['hermesDesktop']

    // Ordinary profile with no distribution_name makes zero requests.
    $profiles.set([{ name: 'plain', display_name: 'Plain' }] as never)
    $newChatRoute.set({ connectionId: 'local', profile: 'plain' })
    const { getByRole, rerender } = render(<BelowHarness gatewayOpen />)
    expect(api).not.toHaveBeenCalled()

    // Distribution profile while gateway is closed makes zero requests.
    rerender(<BelowHarness gatewayOpen={false} />)
    act(() => {
      $profiles.set([
        { name: 'coach', distribution_name: 'decision-coach', distribution_source: 'bundled:decision-coach' }
      ] as never)
      $newChatRoute.set({ connectionId: 'local', profile: 'coach' })
    })
    expect(api).not.toHaveBeenCalled()

    // Opening gateway triggers a single deduplicated include_entries=false call.
    rerender(<BelowHarness gatewayOpen />)
    rerender(<BelowHarness gatewayOpen />)
    expect(api).toHaveBeenCalledTimes(1)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        connectionId: 'local',
        path: '/api/profiles/catalog?include_entries=false',
        profile: 'coach'
      })
    )

    await act(async () => {
      pending.resolve({ installed: [{ id: 'decision-coach', name: 'coach', starters: COACH_STARTERS }] })
    })
    await waitFor(() => expect(getByRole('button', { name: 'Weigh two options' })).toBeTruthy())
    expect($agentStarters.get()[agentStartersKey('local', 'coach')]).toEqual(COACH_STARTERS)
  })

  it('loads and replaces drafts in the real ChatBar without auto-sending and protects custom text', async () => {
    $shellChoice.set(true)
    setAgentStarters('local', 'coach', COACH_STARTERS)
    $newChatRoute.set({ connectionId: 'local', profile: 'coach' })
    const onSubmit = vi.fn(async () => true)
    const barState: ChatBarState = {
      model: { canSwitch: false, model: 'm', provider: 'p' },
      tools: { enabled: false, label: '' },
      voice: { enabled: false, active: false }
    }
    let setComposerDraft: ((text: string) => void) | undefined

    function DraftProbe() {
      const aui = useAui()
      setComposerDraft = text => aui.composer().setText(text)
      return null
    }

    function Harness() {
      const runtime = useEmptyRuntime()
      const { around } = useComposerLanding(true, true, 'main', true)
      return (
        <SessionViewProvider value={PRIMARY_SESSION_VIEW}>
          <AssistantRuntimeProvider runtime={runtime}>
            <MemoryRouter>
              <I18nProvider configClient={null} initialLocale="en">
                <DraftProbe />
                <ChatBar
                  busy={false}
                  disabled={false}
                  freshDraftKey="coach-fresh"
                  gateway={null}
                  landing={around}
                  onCancel={vi.fn()}
                  onSubmit={onSubmit}
                  profile="coach"
                  sessionId={null}
                  state={barState}
                />
              </I18nProvider>
            </MemoryRouter>
          </AssistantRuntimeProvider>
        </SessionViewProvider>
      )
    }

    const { container, getByRole, queryByRole } = render(<Harness />)
    const editor = container.querySelector<HTMLDivElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    expect(editor).toBeTruthy()

    // Click first starter: populates draft, marks pressed, never submits.
    fireEvent.click(getByRole('button', { name: 'Weigh two options' }))
    expect(editor.textContent).toBe('Compare role A and role B.')
    expect(getByRole('button', { name: 'Weigh two options' }).getAttribute('aria-pressed')).toBe('true')
    expect(getByRole('button', { name: 'Design a small test' }).getAttribute('aria-pressed')).toBe('false')
    expect(onSubmit).not.toHaveBeenCalled()

    // Click second starter: replaces first cleanly (never concatenates).
    fireEvent.click(getByRole('button', { name: 'Design a small test' }))
    expect(editor.textContent).toBe('What could I test this week?')
    expect(getByRole('button', { name: 'Design a small test' }).getAttribute('aria-pressed')).toBe('true')
    expect(getByRole('button', { name: 'Weigh two options' }).getAttribute('aria-pressed')).toBe('false')
    expect(onSubmit).not.toHaveBeenCalled()

    // Typing custom text in the live DOM before the typing debounce flushes refuses overwrite and hides the strip.
    editor.textContent = 'My own custom question'
    fireEvent.click(getByRole('button', { name: 'Weigh two options' }))
    expect(editor.textContent).toBe('My own custom question')
    expect(queryByRole('group', { name: 'Conversation starters' })).toBeNull()

    // Clearing the composer brings the starter pills back; pre-filled starter marks matching pill pressed.
    await act(async () => setComposerDraft?.(''))
    expect(getByRole('group', { name: 'Conversation starters' })).toBeTruthy()
    await act(async () => setComposerDraft?.('Compare role A and role B.'))
    expect(getByRole('button', { name: 'Weigh two options' }).getAttribute('aria-pressed')).toBe('true')
  })
})
