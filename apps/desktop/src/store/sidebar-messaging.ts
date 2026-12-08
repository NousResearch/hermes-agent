import { backendScopeKey } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { isMessagingSource, messagingSessionSource } from '@/lib/session-source'
import type { SessionInfo } from '@/types/hermes'

import {
  type DesktopActionVia,
  type DesktopFeatureArea,
  recordAction,
  recordFeatureUse
} from './desktop-metrics'
import { recordIaAction } from './ia-metrics'
import { $sidebarHideMessaging } from './layout'
import { $messagingPlatformTotals, $messagingSessions, $sessions } from './session'
import { $removedSessionIds } from './session-removal'
import { $archivedSessions } from './sidebar-archive'

/** True when `gateway_platforms` reports at least one external messaging platform
 *  (stripping any `<profile>:` multiplexer prefix and ignoring non-messaging entries like `push`). */
export function hasMessagingGatewayPlatform(
  gatewayPlatforms: Record<string, unknown> | null | undefined
): boolean {
  if (!gatewayPlatforms) {
    return false
  }

  return Object.keys(gatewayPlatforms).some(key => {
    const platform = key.includes(':') ? key.slice(key.lastIndexOf(':') + 1) : key

    return messagingSessionSource(platform) !== null
  })
}

/** Whether the active gateway status snapshot reports any enabled/connected messaging platform. */
export const $messagingGatewayPlatformsEnabled = atom(false)

/** Whether the Messaging page observed any configured+enabled platform for the active profile. */
export const $messagingConfiguredPlatformsEnabled = atom(false)

export const $messagingPlatformsEnabled = computed(
  [$messagingGatewayPlatformsEnabled, $messagingConfiguredPlatformsEnabled],
  (gatewayEnabled, configuredEnabled) => gatewayEnabled || configuredEnabled
)

export function setMessagingGatewayPlatformsEnabled(enabled: boolean): void {
  if ($messagingGatewayPlatformsEnabled.get() !== enabled) {
    $messagingGatewayPlatformsEnabled.set(enabled)
  }
}

export function setMessagingConfiguredPlatformsEnabled(enabled: boolean): void {
  if ($messagingConfiguredPlatformsEnabled.get() !== enabled) {
    $messagingConfiguredPlatformsEnabled.set(enabled)
  }
}

// Reset per-profile runtime platform flags on scope switch so one profile's
// enabled messaging cannot leak eligibility onto another profile.
let observedScope = backendScopeKey($apiRequestScope.get().connectionId, $apiRequestScope.get().profile)

$apiRequestScope.listen(next => {
  const nextScope = backendScopeKey(next.connectionId, next.profile)

  if (nextScope === observedScope) {
    return
  }

  observedScope = nextScope
  $messagingGatewayPlatformsEnabled.set(false)
  $messagingConfiguredPlatformsEnabled.set(false)
})

function hasUnremovedMessagingRow(rows: readonly SessionInfo[], removed: ReadonlySet<string>): boolean {
  return rows.some(row => !row.hidden && !removed.has(row.id) && isMessagingSource(row.source))
}

/** True when ANY unfiltered session pool or backend total reports messaging chat history
 *  (including after a platform has been disconnected, and while "Hide messaging chats" is on). */
export const $sidebarHasMessagingHistory = computed(
  [$messagingSessions, $messagingPlatformTotals, $sessions, $archivedSessions, $removedSessionIds],
  (messaging, totals, sessions, archived, removed) => {
    if (Object.values(totals).some(total => total > 0)) {
      return true
    }

    return (
      hasUnremovedMessagingRow(messaging, removed) ||
      hasUnremovedMessagingRow(sessions, removed) ||
      hasUnremovedMessagingRow(archived, removed)
    )
  }
)

/** True when the Chats sidebar has messaging enabled OR messaging history (HADESK-611).
 *  Controls visibility of the Source -> Hide messaging chats filter and eligibility denominator. */
export const $sidebarMessagingEligible = computed(
  [$messagingPlatformsEnabled, $sidebarHasMessagingHistory],
  (enabled, hasHistory) => enabled || hasHistory
)

/** Effective hide-messaging filter state: only active when the sidebar is eligible. */
export const $sidebarEffectiveHideMessaging = computed(
  [$sidebarMessagingEligible, $sidebarHideMessaging],
  (eligible, hide) => eligible && hide
)

/** Daily-unique messaging-sidebar state areas for the active sidebar snapshot. */
export function sidebarMessagingStateAreas(state: {
  eligible: boolean
  hideMessaging: boolean
  sidebarOpen: boolean
}): DesktopFeatureArea[] {
  if (!state.sidebarOpen || !state.eligible) {
    return []
  }

  return state.hideMessaging
    ? ['sidebar_messaging_eligible', 'sidebar_messaging_hidden']
    : ['sidebar_messaging_eligible']
}

/** Record daily-unique eligible sidebar view and effective hidden state (consent-gated).
 *  Ineligible sidebars emit nothing so they never enter the adoption denominator. */
export function recordSidebarMessagingView(
  eligible: boolean,
  hideMessaging: boolean,
  now: number = Date.now()
): void {
  for (const area of sidebarMessagingStateAreas({ eligible, hideMessaging, sidebarOpen: true })) {
    recordFeatureUse(area, now)
  }
}

/** Apply an explicit user toggle (or Reset) of "Hide messaging chats".
 *  Emits consent-gated telemetry ONLY when eligible and the value actually changes — never on
 *  hydration, rerender, or clearing a stale hidden flag on an ineligible sidebar. */
export function applySidebarHideMessagingChange(next: boolean, via?: DesktopActionVia): boolean {
  const prev = $sidebarHideMessaging.get()

  if (prev === next) {
    return false
  }

  const eligible = $sidebarMessagingEligible.get()

  $sidebarHideMessaging.set(next)

  if (via && eligible) {
    recordAction(next ? 'ia.messaging_filter.hidden' : 'ia.messaging_filter.shown', via)

    if (next) {
      recordFeatureUse('sidebar_messaging_hidden')
    }
  }

  return true
}

/** Record an actual open transition of the messaging platform tooltip on hover or keyboard focus. */
export function recordMessagingSourceTooltipShown(): void {
  recordFeatureUse('sidebar_messaging_tooltip_shown')
  recordIaAction('ia.messaging_filter.tooltip_shown', 'state')
}

export function resetSidebarMessagingStateForTests(): void {
  $messagingGatewayPlatformsEnabled.set(false)
  $messagingConfiguredPlatformsEnabled.set(false)
  $sidebarHideMessaging.set(false)
}
