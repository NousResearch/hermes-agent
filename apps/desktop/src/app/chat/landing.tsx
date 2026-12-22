import { useStore } from '@nanostores/react'
import { type ReactNode, useMemo, useRef, useState } from 'react'

import { LandingGreeting } from '@/app/discovery/starter-ideas'
import { $introHoldsThread } from '@/components/onboarding/first-run/intro'
import { useStoreSelector } from '@/lib/use-session-slice'
import { getLastFocusedChat } from '@/store/last-focused-chat'
import { $introView } from '@/store/onboarding-intro'
import { $activeGatewayProfile } from '@/store/profile'
import { $freshDraftReady, getRememberedSessionId } from '@/store/session'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { $signUpRequired } from '@/store/visitor-access'
import { isMainWindow } from '@/store/windows'

import type { ComposerTarget } from './composer/focus'

/** Classic's first-run intro on the main window's primary chat; the redesign's setup guide
 *  replaces it, so none of it holds the thread or marks the guide as arrived there. */
export function useClassicIntro(isPrimary: boolean) {
  const setupGuide = useStore($setupGuideOnboarding)
  const classicPrimary = !setupGuide && isPrimary && isMainWindow()
  const introHoldsThread = useStore($introHoldsThread) && classicPrimary
  const guideStarted = useStoreSelector($introView, view => view === 'intro' || view === 'ended') && !setupGuide

  return { classicPrimary, guideStarted, introHoldsThread }
}

/** The launch will leave the new chat for the one that was open at quit (`useRememberedNavigation`). */
const reopensLastChat = (): boolean =>
  Boolean(getLastFocusedChat() || getRememberedSessionId($activeGatewayProfile.get()))

/**
 * Whether the new chat's empty draft is on screen. The store answers once the gateway has opened. A
 * launch that stays on the new chat lays it out from its first frame, so the composer does not move
 * under what is already being typed.
 */
export function useDraftReady(chatOpen: boolean): boolean {
  const ready = useStore($freshDraftReady)
  const [opensNewChat] = useState(() => !reopensLastChat())
  const launchingRef = useRef(true)

  if (ready || chatOpen) {
    launchingRef.current = false
  }

  return ready || (opensNewChat && launchingRef.current)
}

export function useChatLanding(
  showIntro: boolean,
  onboarding: boolean,
  setup: boolean,
  personality?: string,
  seed?: number
) {
  const enabled = usePortalShell()
  const centered = enabled && showIntro && !onboarding && !setup

  return { centered, intro: showIntro && !centered ? { personality, seed } : undefined }
}

interface ComposerLanding {
  /** What the landing lays above the composer: a newcomer's greeting. */
  around?: { above: ReactNode }
  /** The composer waits for a connection, except a visitor's who must sign up: what they send is
   *  held, never sent. */
  disabled: boolean
}

/** The composer's part in the primary chat's centred landing. */
export function useComposerLanding(
  centered: boolean,
  primary: boolean,
  target: ComposerTarget,
  gatewayOpen: boolean
): ComposerLanding {
  const signUpRequired = useStore($signUpRequired)
  const landing = centered && primary

  const around = useMemo(
    () => (landing ? { above: <LandingGreeting target={target} /> } : undefined),
    [landing, target]
  )

  return { around, disabled: !gatewayOpen && !signUpRequired }
}
