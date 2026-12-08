import { backendScopeKey } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { isMessagingSource } from '@/lib/session-source'
import type { SessionInfo } from '@/types/hermes'

import { type DesktopActionVia, recordFeatureUse } from './desktop-metrics'
import { recordIaAction } from './ia-metrics'
import { $sidebarHideMessaging } from './layout'
import { $messagingPlatformTotals, $messagingSessions, $sessions } from './session'
import { $removedSessionIds } from './session-removal'
import { $archivedSessions } from './sidebar-archive'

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

/** Record daily-unique eligible sidebar view and effective hidden state (consent-gated).
 *  Ineligible sidebars emit nothing so they never enter the adoption denominator. */
export function recordSidebarMessagingView(eligible: boolean, hideMessaging: boolean): void {
  if (!eligible) {
    return
  }

  recordFeatureUse('sidebar_messaging_eligible')

  if (hideMessaging) {
    recordFeatureUse('sidebar_messaging_hidden')
  }
}

/** Apply an explicit user toggle (or Reset) of "Hide messaging chats".
 *  Emits consent-gated telemetry ONLY when the value actually changes — never on hydration or rerender. */
export function applySidebarHideMessagingChange(next: boolean, via?: DesktopActionVia): boolean {
  const prev = $sidebarHideMessaging.get()

  if (prev === next) {
    return false
  }

  $sidebarHideMessaging.set(next)

  if (via) {
    recordIaAction(next ? 'ia.messaging_filter.hidden' : 'ia.messaging_filter.shown', via)

    if (next && $sidebarMessagingEligible.get()) {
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
