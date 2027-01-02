import './gateway-connecting-overlay.css'

import type { ConnectionState } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { useIsCloudPrimary } from '@/app/gateway/hooks/cloud-primary'
import wingUrl from '@/assets/wing-engraved.png'
import { LocalAgentFallback } from '@/components/local-agent/local-agent-recovery'
import { $firstRunRemoteSetupOpen } from '@/components/shell-modal-hosts'
import { Button } from '@/components/ui/button'
import { prefersReducedMotion } from '@/hooks/use-media-query'
import { useI18n } from '@/i18n'
import { bootLoadingHeadline } from '@/lib/boot-copy'
import { wakingMessage } from '@/lib/cloud-waking'
import { cn } from '@/lib/utils'
import type { MountedWingBreeze } from '@/lib/wing-breeze/dom'
import downstrokeBursts from '@/lib/wing-breeze/downstroke-bursts.json'
import type { DeepPartial, WingBreezeSettings } from '@/lib/wing-breeze/engine'
import { useWingInk } from '@/lib/wing-breeze/portal-ink'
import { WingBreeze } from '@/lib/wing-breeze/wing-breeze'
import { $desktopBoot, type DesktopBootState, triggerInPlaceBootRetry } from '@/store/boot'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { $windowMachineUpdating } from '@/store/machine-updating'
import { $notifications } from '@/store/notifications'
import { $decideExit, $introStartExit, $introView } from '@/store/onboarding-intro'
import { $onboardingDecided, onboardingWasNotDue } from '@/store/onboarding-presence'
import { $remoteLaunchActive } from '@/store/remote-launch'
import { $gatewayState } from '@/store/session'
import { $decideExit as $guideDecideExit } from '@/store/setup-guide'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { isMainWindow } from '@/store/windows'

// The wing the loading screen is drawn with (HADESK-464): the shipped `downstroke-bursts` preset —
// JSON, so its union-typed settings arrive as plain strings — re-tinted to the Portal's brand ink,
// on a transparent background, in the loading screen's own frame.
const WING = downstrokeBursts as DeepPartial<WingBreezeSettings>
const WING_DISSOLVE = WING.dissolve?.strengthPct ?? 0
const WING_SETTINGS: DeepPartial<WingBreezeSettings> = {
  ...WING,
  background: null,
  wing: { ...WING.wing, dotSize: 1, widthPct: 42, offsetXPct: 3, offsetYPct: 4 }
}

// The exit (ms): the wing dissolves while the screen fades over an app that already takes input.
// Matches the `duration-[240ms]` below (DESIGN.md `--portal-motion-slow`).
const EXIT_MS = 240
// Preview-only: how long to "connect" for, and the pause before replaying.
const PREVIEW_CONNECT_MS = 2600
const PREVIEW_REPLAY_MS = 1100

type Phase = 'live' | 'leaving' | 'gone'
/** Dev affordance: `?connecting=1` loops the exit; `?connecting=still` holds the wing for a look. */
type Preview = 'loop' | 'still'

// Dev affordance: a warm Cmd+R reconnects almost instantly, so the screen would only flash. Load with
// `?connecting=1` to force a looping preview, or `?connecting=still` to keep it up and inspect it.
function forcedPreview(): Preview | null {
  if (!import.meta.env.DEV || typeof window === 'undefined') {
    return null
  }

  try {
    const value = new URLSearchParams(window.location.search).get('connecting')
    if (value === '1') {
      return 'loop'
    }
    if (value === 'still') {
      return 'still'
    }

    return null
  } catch {
    return null
  }
}

// The full-screen connecting overlay is for initial boot only. After a
// healthy boot, flaky networks / sleep-wake can drop the socket and flip the
// gateway state back to closed/error while the app reconnects. Do not cover
// the chat then — users should still be able to type drafts, open settings,
// and recover instead of staring at a modal loading screen.
function isInitialConnect(
  boot: DesktopBootState,
  gatewaySwitching: boolean,
  gatewayState: ConnectionState,
  coldBootDone: boolean
): boolean {
  const initialBootActive = boot.visible || boot.running || boot.progress < 100

  return !coldBootDone && !gatewaySwitching && gatewayState !== 'open' && !boot.error && initialBootActive
}

interface ConnectingOverlayViewProps {
  headline: string
  waitingForRemote: boolean
  onExit: (() => void) | null
  onWingReady: (api: MountedWingBreeze) => void
  phase: Phase
  subtitle: string
}

/** The first-run start outlasted the boot budget: it keeps waiting, and the person may go on without setup. */
function SlowSetupStart({ onExit }: { onExit: () => void }) {
  const { t } = useI18n()

  return (
    <div className="grid max-w-xs justify-items-center gap-3 text-center" role="status">
      <div className="text-sm font-medium text-foreground">{t.onboarding.setupSlowTitle}</div>
      <div className="text-xs text-muted-foreground">{t.onboarding.setupSlowBody}</div>
      <Button onClick={onExit} size="sm" type="button" variant="secondary">
        {t.onboarding.continueWithoutSetup}
      </Button>
    </div>
  )
}

// Leave automatic recovery running. Only a slow first dial needs an escape hatch;
// after boot the shell already owns reconnection and unsent drafts.
function SlowRemoteActions() {
  const { t } = useI18n()
  const [slow, setSlow] = useState(false)
  const [editable, setEditable] = useState(false)
  const [retrying, setRetrying] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSlow(true)
      void window.hermesDesktop
        ?.getConnectionConfig()
        .then(config => setEditable(!config.envOverride))
        .catch(() => setError(t.boot.errors.ipcBridgeUnavailable))
    }, 5000)

    return () => window.clearTimeout(timer)
  }, [t])

  if (!slow) {
    return null
  }

  const retry = async () => {
    setRetrying(true)
    setError(null)

    try {
      // A new renderer dial alone would join the same pending primary.
      const { ok } = await window.hermesDesktop.resetBootstrap()

      if (!ok) {
        throw new Error(t.boot.errors.ipcBridgeUnavailable)
      }

      if (!triggerInPlaceBootRetry()) {
        window.location.reload()
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t.boot.errors.ipcBridgeUnavailable)
    } finally {
      setRetrying(false)
    }
  }

  return (
    <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
      <Button data-remote-boot-retry="" disabled={retrying} onClick={() => void retry()} size="sm">
        {t.boot.failure.retry}
      </Button>
      {editable && (
        <Button disabled={retrying} onClick={() => $firstRunRemoteSetupOpen.set(true)} size="sm" variant="secondary">
          {t.install.connectExistingTitle}
        </Button>
      )}
      <LocalAgentFallback disabled={retrying} />
      {error && <p role="alert">{error}</p>}
    </div>
  )
}

function ConnectingOverlayView({
  headline,
  onExit,
  onWingReady,
  phase,
  subtitle,
  waitingForRemote
}: ConnectingOverlayViewProps) {
  const leaving = phase !== 'live'
  const { t } = useI18n()
  const updating = useStore($windowMachineUpdating)
  const waking =
    wakingMessage(useStore($notifications)) ?? (updating && t.boot.errors.machineUpdating(updating.machine))
  const headlineRef = useRef<HTMLHeadingElement | null>(null)
  const ink = useWingInk(headlineRef)
  const settings = useMemo(() => ({ ...WING_SETTINGS, ink }), [ink])
  return (
    <div
      aria-hidden={leaving || undefined}
      className={cn(
        'fixed inset-0 z-(--z-connecting) grid place-items-center bg-(--ui-chat-surface-background) transition-opacity duration-[240ms] ease-out',
        leaving ? 'pointer-events-none opacity-0' : 'opacity-100'
      )}
      // Masks the whole app while booting — must stay filled under window
      // glass or the shell shows through. Contract: `[data-glass-opaque]`
      // in styles.css.
      data-glass-opaque=""
      inert={leaving || undefined}
    >
      {onExit ? (
        <SlowSetupStart onExit={onExit} />
      ) : (
        <div className="portal-connecting-stack">
          <div className="portal-connecting-wing">
            <WingBreeze className="portal-connecting-canvas" onReady={onWingReady} settings={settings} src={wingUrl} />
          </div>
          <div className="portal-connecting-copy" role="status">
            <h1 className="portal-connecting-headline" ref={headlineRef}>
              {headline}
            </h1>
            <p className="portal-connecting-subtitle">{subtitle}</p>
            {waking && <p className="text-xs text-muted-foreground">{waking}</p>}
          </div>
          {waitingForRemote && !leaving && <SlowRemoteActions />}
        </div>
      )}
    </div>
  )
}

/**
 * Held until the app knows whether onboarding runs, so the chat never flashes before it. The due check
 * has no deadline: past its budget (`decideOnboarding`) this overlay offers Continue, which releases the
 * app for this launch. Once onboarding runs, the first-run intro's `starting` screen is this overlay and
 * stays up until its chat is open, offering a way out when the start is slow. A rerun from Settings
 * brings that screen back after boot. A `returning` client, last told that onboarding is not due, holds
 * nothing.
 */
function useOnboardingHold(preview: Preview | null, returning: boolean) {
  const setupGuide = useStore($setupGuideOnboarding)
  const onboardingDecided = useStore($onboardingDecided)
  const introView = useStore($introView)
  const introStartExit = useStore($introStartExit)
  const decideExit = useStore($decideExit)
  const guideDecideExit = useStore($guideDecideExit)

  const watching = !preview && isMainWindow()
  const introStarting = watching && !setupGuide && introView === 'starting'
  const deciding = watching && !onboardingDecided && !returning

  return {
    holds: introStarting || deciding,
    introStarting,
    onExit: introStarting ? introStartExit : deciding ? (setupGuide ? guideDecideExit : decideExit) : null
  }
}

/**
 * A returning user's launch opens the app itself, gateway up or still starting, as a Cloud primary's does:
 * the last sidebar page is there and the composer takes a draft (#114122) while its placeholder says
 * Hermes is starting. A start that failed once goes on behind the loading screen.
 */
function useShellFirst(returning: boolean, returningRemote: boolean, boot: DesktopBootState): boolean {
  const failedRef = useRef(false)

  if (boot.error || (returningRemote && boot.phase === 'renderer.boot.retry')) {
    failedRef.current = true
  }

  return (returning || returningRemote) && !failedRef.current
}

export function GatewayConnectingOverlay() {
  const gatewayState = useStore($gatewayState)
  const boot = useStore($desktopBoot)
  const gatewaySwitching = useStore($gatewaySwitching)
  const returningRemote = useStore($remoteLaunchActive)
  const [startedReturningRemote] = useState(() => $remoteLaunchActive.get())
  const [preview] = useState(forcedPreview)
  // Read once: this launch's own answer is for the next one.
  const [returning] = useState(onboardingWasNotDue)
  const {
    holds: onboardingHolds,
    introStarting,
    onExit
  } = useOnboardingHold(preview, returning || startedReturningRemote)
  const reduce = prefersReducedMotion()
  const { t } = useI18n()
  const wingApi = useRef<MountedWingBreeze | null>(null)
  // Under reduced motion the exit is skipped outright — no dissolve, no fade — so the screen unmounts
  // the instant the gateway opens. E2E screenshots rely on that to avoid catching it mid-fade.
  const [phase, setPhase] = useState<Phase>('live')
  // Once cold boot has completed once, never resurrect the fullscreen overlay
  // — soft gateway switches keep the shell and reskeleton the sidebar instead.
  const coldBootDoneRef = useRef(false)

  const bootDone = !boot.running && boot.progress >= 100 && !boot.error

  if (bootDone) {
    coldBootDoneRef.current = true
  }

  // A Cloud primary is available asleep or waking: the app start renders the shell at once.
  const cloudPrimary = useIsCloudPrimary()
  const initialConnect =
    !cloudPrimary && isInitialConnect(boot, gatewaySwitching, gatewayState, coldBootDoneRef.current)

  // Latches once we've actually shown the overlay, so the brief frame where
  // gatewayState flips to "open" (connecting -> false) before the exit phase
  // kicks in doesn't unmount us and cause a flash.
  const shownRef = useRef(false)

  const shellFirst = useShellFirst(returning, returningRemote, boot)
  const connecting = initialConnect && !shellFirst

  // Run onboarding again (Settings) brings the starting screen back over an app that already booted.
  if (preview || connecting || introStarting) {
    shownRef.current = true
  }

  useEffect(() => {
    if (introStarting && phase !== 'live') {
      setPhase('live')
    }
  }, [introStarting, phase])

  // Kick off the exit when connected: a real connect (or a booted window whose primary waits on the
  // user), or a faked timer in preview. `?connecting=still` never leaves.
  useEffect(() => {
    if (phase !== 'live' || preview === 'still') {
      return
    }

    if (preview) {
      const id = window.setTimeout(() => setPhase('leaving'), PREVIEW_CONNECT_MS)

      return () => window.clearTimeout(id)
    }

    // A booted window whose primary waits on the user (a Cloud machine's refused Nous login, parked
    // on its Sign in again prompt) leaves too: boot is done, and the prompt must not sit behind this.
    // A Cloud primary is available while its first dial is still out (asleep or cold-starting): the
    // screen shown before the saved rows named it leaves without waiting on that dial.
    const ready = gatewayState === 'open' || bootDone || cloudPrimary

    if (ready && shownRef.current && !onboardingHolds) {
      setPhase(reduce ? 'gone' : 'leaving')
    }
  }, [phase, preview, gatewayState, bootDone, cloudPrimary, onboardingHolds, reduce])

  // The dissolve: the wing sheds its last feathers while the screen fades.
  // The phase advances on the clock rather than on the animation, so a canvas that never mounted
  // (jsdom, a blocked canvas) and a background tab both finish the exit on time.
  useEffect(() => {
    if (phase !== 'leaving') {
      return
    }

    const api = wingApi.current
    let raf = 0

    if (api) {
      const startedAt = performance.now()
      const step = (now: number) => {
        const k = Math.min(1, (now - startedAt) / EXIT_MS)
        const eased = k * k * (3 - 2 * k)
        api.update({ dissolve: { strengthPct: WING_DISSOLVE + (100 - WING_DISSOLVE) * eased } })
        if (k < 1) {
          raf = requestAnimationFrame(step)
        }
      }

      raf = requestAnimationFrame(step)
    }

    const id = window.setTimeout(() => setPhase('gone'), EXIT_MS)

    return () => {
      cancelAnimationFrame(raf)
      window.clearTimeout(id)
    }
  }, [phase])

  useEffect(() => {
    // Preview replays so we can keep watching the transition, from a whole wing again.
    if (phase === 'gone' && preview === 'loop') {
      const id = window.setTimeout(() => {
        wingApi.current?.update({ dissolve: { strengthPct: WING_DISSOLVE } })
        setPhase('live')
      }, PREVIEW_REPLAY_MS)

      return () => window.clearTimeout(id)
    }
  }, [phase, preview])

  // Boot failed — BootFailureOverlay owns the screen; don't linger behind it.
  if (boot.error && !preview) {
    return null
  }

  // Real connect: once the fade finishes, get out of the way for good.
  if (phase === 'gone' && !preview) {
    return null
  }

  // Never showed (e.g. gateway already up on a warm reload) — stay out.
  if (!preview && !connecting && !shownRef.current) {
    return null
  }

  return (
    <ConnectingOverlayView
      headline={bootLoadingHeadline(t)}
      onExit={onExit}
      onWingReady={api => {
        wingApi.current = api
      }}
      phase={phase}
      subtitle={t.boot.loadingSubtitle}
      waitingForRemote={
        !preview && connecting && boot.phase === 'backend.remote' && window.hermesDesktop?.remoteOnlyBackend === true
      }
    />
  )
}
