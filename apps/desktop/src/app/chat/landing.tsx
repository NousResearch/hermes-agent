import { useStore } from '@nanostores/react'
import { type ReactNode, useMemo } from 'react'

import { useIntroUnlessHeld } from '@/app/discovery/held-exchange'
import { ExampleTasks, LandingGreeting } from '@/app/discovery/starter-ideas'
import { $introHoldsThread } from '@/components/onboarding/first-run/intro'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $introView } from '@/store/onboarding-intro'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { $signUpRequired } from '@/store/visitor-access'
import { isMainWindow } from '@/store/windows'

import type { ComposerTarget } from './composer/focus'
import { shouldShowIntro } from './intro-visibility'

/** Classic's first-run intro on the main window's primary chat; the redesign's setup guide
 *  replaces it, so none of it holds the thread or marks the guide as arrived there. */
export function useClassicIntro(isPrimary: boolean) {
  const setupGuide = useStore($setupGuideOnboarding)
  const classicPrimary = !setupGuide && isPrimary && isMainWindow()
  const introHoldsThread = useStore($introHoldsThread) && classicPrimary
  const guideStarted = useStoreSelector($introView, view => view === 'intro' || view === 'ended') && !setupGuide

  return { classicPrimary, guideStarted, introHoldsThread }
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

/** A fresh, empty primary draft with the Welcome screen setting set aside, while no first-run intro
 *  or setup chat holds it: example tasks asked for from the tray still show when the greeting is off. */
export function isBareEmptyDraft(
  draft: Omit<Parameters<typeof shouldShowIntro>[0], 'enabled'>,
  onboarding: boolean,
  setup: boolean
): boolean {
  return shouldShowIntro({ ...draft, enabled: true }) && !onboarding && !setup
}

interface ComposerLanding {
  /** What the landing lays above the composer: a newcomer's greeting. */
  around?: { above: ReactNode }
  /** The composer waits for a connection, except a visitor's who must sign up: what they send is
   *  held, never sent. */
  disabled: boolean
}

/** The composer's part in the primary chat's centred landing. `emptyDraft` is a fresh, empty primary
 *  chat whether or not the Welcome screen is on: without the greeting, the example tasks the person
 *  asked for still sit above the composer. They pass the greeting's own gates: the redesign shell
 *  only, and never over a visitor's held message. */
export function useComposerLanding(
  centered: boolean,
  primary: boolean,
  target: ComposerTarget,
  gatewayOpen: boolean,
  emptyDraft = false
): ComposerLanding {
  const signUpRequired = useStore($signUpRequired)
  const portal = usePortalShell()
  // An empty draft is never a routed chat (isBareEmptyDraft), so the held check asks about the new chat.
  const bareUnheld = useIntroUnlessHeld(emptyDraft, { primary, routed: false })
  const landing = centered && primary
  const examplesAlone = !landing && portal && primary && bareUnheld

  const around = useMemo(() => {
    if (landing) {
      return { above: <LandingGreeting target={target} /> }
    }

    return examplesAlone ? { above: <ExampleTasks target={target} /> } : undefined
  }, [examplesAlone, landing, target])

  return { around, disabled: !gatewayOpen && !signUpRequired }
}
