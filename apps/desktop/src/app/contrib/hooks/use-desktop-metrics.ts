/**
 * Wires Desktop love/hate telemetry (store/desktop-metrics.ts) to the app's
 * existing state: the focused gateway + its collection switch, routes, open
 * overlays, workspace mode, user interaction, long frames and the profile
 * count. Main window only; renders nothing.
 */

import { useStore } from '@nanostores/react'
import { useEffect, useMemo } from 'react'

import { $apiRequestScope } from '@/api/client'
import { $artworkChoice, appearanceArtBucket, type StoredArtworkChoice } from '@/app/redesign/artwork'
import { contributedRoutes } from '@/app/routes'
import { $workspaceMode } from '@/components/pane-shell/workspace-scope'
import { $commandPaletteOpen } from '@/store/command-palette'
import { dropHeldConnectionOutcomes, refreshConnectionAppearance } from '@/store/desktop-connection-metrics'
import {
  appearanceModeState,
  bindDesktopMetrics,
  cancelPendingBackendDrop,
  captureDesktopMetricsGate,
  type DesktopFeatureArea,
  interfaceModeState,
  noteInteraction,
  recordFeatureUse,
  recordFriction,
  recordLongFrames,
  routeArea,
  setDesktopBotCount,
  slowFrameBucket,
  tickDesktopMetrics,
  trackArea,
  trackDesktopVisibleTime,
  trackFlow
} from '@/store/desktop-metrics'
import { $findInPage } from '@/store/find-in-page'
import { requestGatewayForAgent } from '@/store/gateway'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { observeInstanceReady } from '@/store/ia-first-result'
import { observeIaFlows } from '@/store/ia-flow-metrics'
import { $interfaceMode, type InterfaceMode } from '@/store/interface-mode'
import { $sidebarOpen, SESSION_SEARCH_FOCUS_EVENT } from '@/store/layout'
import { $portalDensity } from '@/store/portal-density'
import { $portalSidebarStyle } from '@/store/portal-sidebar-style'
import { $profiles, $profilesByConnection, normalizeProfileKey } from '@/store/profile'
import { $modelPickerOpen, $sessionPickerOpen } from '@/store/session'
import { $sessionListDensity } from '@/store/session-list-density'
import { $switcherOpen } from '@/store/session-switcher'
import {
  invalidateSharedMetricsCache,
  readSharedMetricsConsent,
  type SharedMetricsConsent,
  sharedMetricsProfileRequester
} from '@/store/shared-metrics'
import { $portalPreferred, $portalShell } from '@/store/shell-variant'
import {
  $sidebarEffectiveHideMessaging,
  $sidebarMessagingEligible,
  sidebarMessagingStateAreas
} from '@/store/sidebar-messaging'
import { modePref } from '@/themes/context'

import { observeOnboardingMetrics } from './desktop-onboarding-metrics'

const DAY_TICK_MS = 10 * 60_000
const INTERACTION_THROTTLE_MS = 1000

function gateFor(consent: SharedMetricsConsent | null): 'off' | 'on' | null {
  return consent ? (consent.enabled ? 'on' : 'off') : null
}

function botCount(): number {
  const byConnection = [...$profilesByConnection.get().values()].reduce((sum, list) => sum + list.length, 0)

  return byConnection || $profiles.get().length
}

/** The shared state the daily appearance buckets describe. */
export interface DesktopAppearanceState {
  artwork: StoredArtworkChoice | null
  customSkin: boolean
  interfaceMode: InterfaceMode
  mode: string
  portal: boolean
}

/** The daily-unique state areas in effect: always the color mode and the interface mode (Classic
 *  exposes Simple/Advanced too), and background art only where it can paint — the Portal shell with
 *  its own skin. A custom skin replaces the artwork, so those windows report no art state. */
export function appearanceStateAreas(state: DesktopAppearanceState): DesktopFeatureArea[] {
  return [
    appearanceModeState(state.mode),
    ...(state.portal && !state.customSkin ? [appearanceArtBucket(state.artwork)] : []),
    interfaceModeState(state.interfaceMode)
  ]
}

/** Sample daily-unique sidebar messaging eligibility & hidden state at `now` so long-lived windows
 *  re-record on a new UTC day while deduplicating within the same UTC day (HADESK-611). */
export function sampleSidebarMessagingState(now: number = Date.now()): void {
  const areas = sidebarMessagingStateAreas({
    eligible: $sidebarMessagingEligible.get(),
    hideMessaging: $sidebarEffectiveHideMessaging.get(),
    sidebarOpen: $sidebarOpen.get()
  })

  for (const area of areas) {
    recordFeatureUse(area, now)
  }
}

/** Long frames (Long Animation Frames where available, else long tasks) while the window is visible:
 *  every one into the day's histogram, the 100 ms+ ones also as capped slow_frame friction. */
function observeSlowFrames(): () => void {
  if (typeof PerformanceObserver === 'undefined') {
    return () => undefined
  }

  const types = PerformanceObserver.supportedEntryTypes ?? []

  const type = types.includes('long-animation-frame')
    ? 'long-animation-frame'
    : types.includes('longtask')
      ? 'longtask'
      : null

  if (!type) {
    return () => undefined
  }

  const observer = new PerformanceObserver(list => {
    if (document.visibilityState !== 'visible') {
      return
    }

    const entries = list.getEntries()

    recordLongFrames(entries.map(entry => entry.duration))

    for (const entry of entries) {
      const bucket = slowFrameBucket(entry.duration)

      if (bucket) {
        recordFriction('slow_frame', bucket)
      }
    }
  })

  try {
    observer.observe({ buffered: false, type })
  } catch {
    return () => undefined
  }

  return () => observer.disconnect()
}

/** Listen for the committed choice, not a hover preview or the pre-click value. A background
 *  window adopting another window's settings must not win the day's sample. */
export function observeDesktopAppearance(): () => void {
  const refresh = () => {
    if (document.hasFocus()) {
      refreshConnectionAppearance()
    }
  }
  const stops = [
    $portalSidebarStyle.listen(refresh),
    $portalDensity.listen(refresh),
    $sessionListDensity.listen(refresh),
    $portalShell.listen(refresh)
  ]

  return () => stops.forEach(stop => stop())
}

export function useDesktopMetrics({
  enabled,
  gatewayOpen,
  pathname,
  profile
}: {
  enabled: boolean
  gatewayOpen: boolean
  pathname: string
  profile: string
}): void {
  // Both halves from the request scope, which publishes them in one frame: the
  // connection descriptor lags the profile through a switch, and pairing the
  // two dialed the old gateway for the new profile (a stray remote backend).
  const scope = useStore($apiRequestScope)
  const connectionId = scope.connectionId
  const profileKey = normalizeProfileKey(scope.profile ?? profile)

  // Pinned to the focused (connection, profile): never whichever session tile is focused.
  const request = useMemo(
    () =>
      sharedMetricsProfileRequester(
        <T>(method: string, params: Record<string, unknown> = {}) =>
          requestGatewayForAgent<T>(connectionId, profileKey, method, params),
        profileKey
      ),
    [connectionId, profileKey]
  )

  // The focused profile and its collection switch: re-read on attach, profile switch and window
  // focus (a CLI or another window may have changed it meanwhile).
  // Keyed on `scope` too: any publication revokes the bound owner (store/desktop-metrics), so
  // rebind even when the derived key is unchanged (the launch profile becoming named, say).
  useEffect(() => {
    if (!enabled || !gatewayOpen) {
      if (!gatewayOpen) {
        invalidateSharedMetricsCache()
      }

      bindDesktopMetrics(null)

      return
    }

    let cancelled = false
    const profileScope = `${connectionId ?? ''}|${profileKey}`

    const refresh = (force = false) => {
      void captureDesktopMetricsGate(profileScope).then(async applyGate => {
        const consent = await readSharedMetricsConsent(request, {
          cacheKey: `${profileScope}|${applyGate.permit}`,
          maxAgeMs: force ? 0 : 30_000
        })

        // A delayed withdrawal still revokes its original cohort after a switch or rename.
        if (consent && (!cancelled || !consent.enabled)) {
          await applyGate(gateFor(consent), consent.decided)
        } else if (!consent && !cancelled) {
          dropHeldConnectionOutcomes()
        }
      })
    }

    const onFocus = () => refresh(true)

    bindDesktopMetrics(request, profileScope)
    refresh(false)
    window.addEventListener('focus', onFocus)

    return () => {
      cancelled = true
      window.removeEventListener('focus', onFocus)
    }
  }, [connectionId, enabled, gatewayOpen, profileKey, request, scope])

  useEffect(() => {
    const area = enabled
      ? routeArea(
          pathname,
          contributedRoutes().map(route => route.path)
        )
      : null

    if (area) {
      recordFeatureUse(area)
    }
  }, [enabled, pathname])

  useEffect(() => {
    if (!enabled) {
      return
    }

    const overlay =
      (area: 'command_palette' | 'model_picker' | 'session_picker' | 'session_switcher') => (open: boolean) => {
        if (open) {
          recordFeatureUse(area)
        }

        trackFlow(area, open)
      }

    let findActive = $findInPage.get().active
    const onSessionSearch = () => recordFeatureUse('session_search')

    const onInteraction = (() => {
      let last = 0

      return () => {
        const now = Date.now()

        if (now - last >= INTERACTION_THROTTLE_MS) {
          last = now
          noteInteraction(now)

          const portal = $portalPreferred.get()
          const profile = normalizeProfileKey($apiRequestScope.get().profile)

          recordFeatureUse(portal ? 'simplified_sidebar' : 'classic_sidebar', now)

          // Appearance and mode are state, not presses: report the buckets in effect once per day
          // while the app is actually being used.
          const areas = appearanceStateAreas({
            artwork: $artworkChoice.get(),
            customSkin: document.documentElement.hasAttribute('data-custom-skin'),
            interfaceMode: $interfaceMode.get(),
            mode: modePref.resolve(profile),
            portal
          })

          for (const area of areas) {
            recordFeatureUse(area, now)
          }

          sampleSidebarMessagingState(now)
        }
      }
    })()

    const stopVisibleTime = trackDesktopVisibleTime(DAY_TICK_MS + 60_000)
    const onDaySample = () => {
      tickDesktopMetrics()

      if (document.visibilityState === 'visible') {
        sampleSidebarMessagingState()
      }
    }

    const stops = [
      $commandPaletteOpen.listen(overlay('command_palette')),
      $modelPickerOpen.listen(overlay('model_picker')),
      $sessionPickerOpen.listen(overlay('session_picker')),
      $switcherOpen.listen(overlay('session_switcher')),
      $findInPage.listen(next => {
        if (next.active && !findActive) {
          recordFeatureUse('find_in_page')
        }

        findActive = next.active
      }),
      // Bot Mode is the `bots` workspace (components/pane-shell/workspace-scope.ts).
      $workspaceMode.listen(mode => trackArea('bot_mode', mode === 'bots')),
      $gatewaySwitching.listen(switching => switching && cancelPendingBackendDrop()),
      $profiles.listen(() => setDesktopBotCount(botCount())),
      $profilesByConnection.listen(() => setDesktopBotCount(botCount())),
      observeDesktopAppearance(),
      observeSlowFrames(),
      observeOnboardingMetrics(),
      observeIaFlows(),
      observeInstanceReady()
    ]

    setDesktopBotCount(botCount())
    window.addEventListener(SESSION_SEARCH_FOCUS_EVENT, onSessionSearch)
    window.addEventListener('pointerdown', onInteraction, { capture: true, passive: true })
    window.addEventListener('keydown', onInteraction, { capture: true, passive: true })
    window.addEventListener('wheel', onInteraction, { capture: true, passive: true })
    document.addEventListener('visibilitychange', onDaySample)

    const tick = window.setInterval(onDaySample, DAY_TICK_MS)

    return () => {
      stops.forEach(stop => stop())
      window.removeEventListener(SESSION_SEARCH_FOCUS_EVENT, onSessionSearch)
      window.removeEventListener('pointerdown', onInteraction, { capture: true })
      window.removeEventListener('keydown', onInteraction, { capture: true })
      window.removeEventListener('wheel', onInteraction, { capture: true })
      document.removeEventListener('visibilitychange', onDaySample)
      window.clearInterval(tick)
      stopVisibleTime()
    }
  }, [enabled])
}
