import { act, cleanup, render, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $guidanceLedger } from '@/store/guidance-ledger'
import { holdPrompt, takeHeldPrompt } from '@/store/held-prompt'
import { $launchRestore } from '@/store/launch-restore'
import { $freshDraftKey, $freshDraftReady } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { $visitorAccess } from '@/store/visitor-access'

import { useIntroUnlessHeld } from '../discovery/held-exchange'

import { useChatLanding, useComposerLanding, useLaunchDraft } from './landing'

afterEach(() => {
  cleanup()
  $guidanceLedger.set({})
  $shellChoice.set(null)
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

it('lays nothing on the landing in the classic shell', () => {
  $shellChoice.set(false)

  const { result } = renderHook(() => {
    const { centered } = useChatLanding(true, false, false)

    return useComposerLanding(centered, true, 'main', true)
  })

  expect(result.current.around).toBeUndefined()
})
