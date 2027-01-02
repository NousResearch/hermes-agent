import { useStore } from '@nanostores/react'
import { computed, type ReadableAtom } from 'nanostores'
import { type ComponentType, type ReactNode, type RefObject, useEffect, useRef } from 'react'

import { subscribePaneLayoutFrame } from '@/components/pane-shell/geometry'
import { layoutRect, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { existingUserVerdict, type ExistingUserVerdict } from '@/lib/existing-user'
import { $cronJobs } from '@/store/cron'
import { $firstTimeSplash, closeFirstTimeSplash, considerFirstTimeSplash } from '@/store/first-time-splash'
import { observeIaState } from '@/store/ia-metrics'
import type { IaAction } from '@/store/ia-metrics-contract'
import { $onboardingPhase, $setupGuidePhase } from '@/store/onboarding-phase'
import { $profiles } from '@/store/profile'
import { $renameSplash, considerRenameSplash, dismissRenameSplash } from '@/store/rename-splash'
import { $sessions, $sessionsLoadError, $sessionsLoading } from '@/store/session'
import { $signInFailed, dismissSignInRecovery } from '@/store/visitor-access'

import { KeptChatRoutes } from '../contrib/route-cover'

import { FirstTimeSplash } from './first-time-splash'
import { RenameSplash } from './rename-splash'
import { SignInRecovery } from './sign-in-recovery'

interface SplashDefinition {
  /** Why it is on screen (`reopened` from the tray, else `shown`), or null while closed. */
  $open: ReadableAtom<null | 'reopened' | 'shown'>
  consider: (verdict: ExistingUserVerdict) => void
  closeByNav: () => void
  /** Counted once per boot showing while it is the splash on screen (observeSplashesShown). */
  shownAction?: IaAction
  Splash: ComponentType<{ reopened: boolean }>
}

/** The splashes that cover the chat area, first come first. A sign up that came back without signing
 *  the visitor in says so before anything else. The verdict decides which of the other two a person
 *  gets: the rename splash for someone who used Hermes before, the first-time splash for someone new. */
const SPLASHES: readonly SplashDefinition[] = [
  {
    $open: computed($signInFailed, failed => (failed ? 'shown' : null)),
    // Read from the page once (store/visitor-access.ts), not from the machine's verdict.
    consider: () => undefined,
    closeByNav: dismissSignInRecovery,
    Splash: SignInRecovery
  },
  {
    $open: $renameSplash,
    consider: considerRenameSplash,
    closeByNav: () => dismissRenameSplash('nav'),
    shownAction: 'ia.splash.rename_shown',
    Splash: RenameSplash
  },
  {
    $open: $firstTimeSplash,
    consider: considerFirstTimeSplash,
    closeByNav: () => closeFirstTimeSplash('nav'),
    shownAction: 'ia.splash.first_time_shown',
    Splash: FirstTimeSplash
  }
]

/** The splash on screen and why it is there, or null. */
const $shownSplash = computed(
  SPLASHES.map(splash => splash.$open),
  (...reasons): null | { definition: SplashDefinition; reason: 'reopened' | 'shown' } => {
    const index = reasons.findIndex(reason => reason !== null)
    const definition = SPLASHES[index]
    const reason = reasons[index]

    return definition && reason ? { definition, reason } : null
  }
)

/** Count each boot showing from the splash this layer puts on screen, never from a splash that is
 *  merely open behind another one ("Let's try signing in again" comes first). A showing counts once it
 *  is on screen with collection on, even when the consent answer arrives after it opened, and a splash
 *  that was never on screen never counts. A boot showing happens once per page load (the guidance
 *  ledger settles it), so observeIaState's per-load latch keeps a remounted layer, or a showing that
 *  was covered and uncovered, from counting it twice. Reopens count where the tray opens them.
 *  Returns the unsubscribe. */
export function observeSplashesShown(): () => void {
  const stops = SPLASHES.flatMap(definition => {
    const { shownAction } = definition

    if (!shownAction) {
      return []
    }

    const $onScreen = computed($shownSplash, shown => shown?.definition === definition && shown.reason === 'shown')

    return [observeIaState(shownAction, $onScreen)]
  })

  return () => stops.forEach(stop => stop())
}

/** The navigation a splash gives way to: the rail (docked, or in the compact menu sheet) and the
 *  chat sidebar (docked, or as a sheet). */
const NAV_REGIONS = '[data-slot="global-nav"], [data-zone-pane="sessions"], [data-narrow-overlay]'

/** Focus is in a field with text in it, outside the nav a splash leaves live: the message box, or the
 *  answer to a question card. */
function writingInChat(): boolean {
  const field = document.activeElement

  if (!(field instanceof HTMLElement) || field.closest(NAV_REGIONS)) {
    return false
  }

  const isInput = field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement

  const text = isInput ? field.value : field.isContentEditable ? field.textContent : ''

  return Boolean(text?.trim())
}

/** Let each splash decide on the verdict. It can arrive long after the chat is usable, and a splash makes
 *  the chat inert: opening over someone who is writing would drop the rest of what they type, so then
 *  every splash is `held` until the next launch. */
function settleSplashes(verdict: ExistingUserVerdict, held: RefObject<boolean>): void {
  held.current ||= verdict !== 'unknown' && !$shownSplash.get() && writingInChat()

  // The rename splash first: a `fresh` verdict records the newcomer the first-time splash reads.
  if (!held.current) {
    SPLASHES.forEach(splash => splash.consider(verdict))
  } else if (verdict === 'fresh') {
    considerRenameSplash(verdict)
  }
}

/** Settles the splashes from what the machine has told this window, as it arrives, and closes the
 *  open one on any click in the nav (the click still goes where it was going). Renders nothing, so
 *  the session list's churn re-renders only this. */
function SplashTriggers() {
  const sessions = useStore($sessions)
  const loading = useStore($sessionsLoading)
  const failed = useStore($sessionsLoadError)
  const profiles = useStore($profiles)
  const routines = useStore($cronJobs)
  const onboarding = useStore($onboardingPhase)
  const setupGuide = useStore($setupGuidePhase)
  const open = useStore($shownSplash) !== null

  const verdict = existingUserVerdict({
    sessionsSettled: !loading && !failed,
    setupRunning: onboarding === 'shown' || setupGuide === 'shown',
    chats: sessions.length,
    agents: profiles.length,
    routines: routines.length
  })

  const held = useRef(false)

  useEffect(() => settleSplashes(verdict, held), [verdict])

  useEffect(() => {
    if (!open) {
      return
    }

    // Capture: a nav control may stop propagation, or unmount what was clicked.
    const onClick = (event: MouseEvent) => {
      if (event.target instanceof Element && event.target.closest(NAV_REGIONS)) {
        $shownSplash.get()?.definition.closeByNav()
      }
    }

    document.addEventListener('click', onClick, true)

    return () => document.removeEventListener('click', onClick, true)
  }, [open])

  return null
}

interface SplashCoveredRoutesProps {
  chat: ReactNode
  pages: ReactNode
}

// Keep the splash scrollport above the fixed toast stack and keep its scrolled artwork aligned to
// window coordinates across sidebar collapse/resize, split panes, UI zoom, and inset titlebars.
export function attachSplashLayer(layer: HTMLDivElement | null) {
  if (!layer) {
    return
  }

  const syncOrigin = () => {
    const rect = layoutRect(layer)

    // A hidden layer has no origin: leave the stylesheet's fallback instead of 0px.
    if (rect.width === 0 && rect.height === 0) {
      layer.style.removeProperty('--artwork-origin-x')
      layer.style.removeProperty('--artwork-origin-y')

      return
    }

    layer.style.setProperty('--artwork-origin-x', `${Math.round(rect.left)}px`)
    layer.style.setProperty('--artwork-origin-y', `${Math.round(rect.top)}px`)
  }

  const region = document.querySelector<HTMLElement>('.hermes-toast-region')
  const observer = new ResizeObserver(() => {
    syncOrigin()

    if (region) {
      layer.style.paddingBlockEnd = region.offsetHeight ? `calc(${region.offsetHeight}px + 0.75rem)` : ''
    }
  })

  syncOrigin()
  // A pane flip, hide or keyboard resize can move the layer without resizing it.
  const paneLayout = subscribePaneLayoutFrame(syncOrigin)
  const stopZoom = onBrowserZoomSettled(syncOrigin)
  observer.observe(layer)

  if (region) {
    observer.observe(region)
  }

  window.addEventListener('resize', syncOrigin)

  return () => {
    paneLayout.dispose()
    stopZoom()
    observer.disconnect()
    window.removeEventListener('resize', syncOrigin)
  }
}

/**
 * The redesigned workspace pane's routes with the splash over them: the splash fills the chat area
 * while the nav around it stays live, and whatever it covers (the kept chat, a page) is inert under
 * it and gets its focus back when it closes (route-cover.tsx).
 */
export function SplashCoveredRoutes({ chat, pages }: SplashCoveredRoutesProps) {
  const shown = useStore($shownSplash)

  // Counted while this layer is mounted, the only place a splash is painted.
  useEffect(observeSplashesShown, [])

  return (
    <>
      <SplashTriggers />
      <KeptChatRoutes
        chat={chat}
        cover={
          shown && (
            <div className="discovery-splash-layer" data-slot="discovery-splash-layer" ref={attachSplashLayer}>
              <shown.definition.Splash reopened={shown.reason === 'reopened'} />
            </div>
          )
        }
        pages={pages}
      />
    </>
  )
}
