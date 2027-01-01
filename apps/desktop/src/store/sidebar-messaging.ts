import { backendScopeKey } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { $apiRequestScope, type ProfileScope } from '@/api/client'
import {
  $discoveredMessagingSourcesVersion,
  filedSource,
  isMessagingSource,
  isNonMessagingSourceId,
  messagingSessionSource,
  registerMessagingPlatformSources,
  resetDiscoveredMessagingSourcesForTests
} from '@/lib/session-source'
import type { SessionInfo } from '@/types/hermes'

import {
  type DesktopActionVia,
  type DesktopFeatureArea,
  recordAction,
  recordFeatureUse
} from './desktop-metrics'
import { recordIaAction } from './ia-metrics'
import { $sidebarHideMessaging } from './layout'
import { $messagingSessions, $sessions } from './session'
import { $removedSessionIds } from './session-removal'
import { $archivedSessions } from './sidebar-archive'

/** Resolve a Messaging Settings scope (or active request scope) to the canonical `backendScopeKey`
 *  used to match the sidebar's active `(connectionId, profile)` scope. */
export function resolveSidebarMessagingScopeKey(scope?: ProfileScope): string {
  const active = $apiRequestScope.get()

  if (scope === undefined) {
    return backendScopeKey(active.connectionId, active.profile)
  }

  if (scope === null) {
    return backendScopeKey(active.connectionId, 'default')
  }

  if (typeof scope === 'string') {
    return backendScopeKey(active.connectionId, scope.trim() || 'default')
  }

  const connectionId = (scope.connectionId ?? '').trim() || active.connectionId
  const profile = (scope.profile ?? '').trim() || 'default'

  return backendScopeKey(connectionId, profile)
}

/** True when `gateway_platforms` reports at least one external messaging platform
 *  owned by the active sidebar profile (bare keys, `<activeProfile>:<platform>`, or any
 *  `<profile>:<platform>` in the unified `'__all__'`/`'all'` view), while still registering
 *  newly discovered plugin platform adapters across all profiles and ignoring `plugin:*`
 *  and non-messaging entries like `push` or `a2a`. */
export function hasMessagingGatewayPlatform(
  gatewayPlatforms: Record<string, unknown> | null | undefined
): boolean {
  if (!gatewayPlatforms) {
    return false
  }

  const activeProfile = ($apiRequestScope.get().profile || 'default').trim().toLowerCase()
  const unifiedScope = activeProfile === '__all__' || activeProfile === 'all'
  const discovered: string[] = []
  const eligible: string[] = []

  for (const key of Object.keys(gatewayPlatforms)) {
    const normalizedKey = key.trim().toLowerCase()

    if (normalizedKey.startsWith('plugin:')) {
      continue
    }

    const parts = normalizedKey.split(':')

    if (parts.length > 2 || (parts.length === 2 && !parts[0])) {
      continue
    }

    const platform = parts[parts.length - 1]

    if (isNonMessagingSourceId(platform)) {
      continue
    }

    discovered.push(platform)

    if (parts.length === 1 || unifiedScope || parts[0] === activeProfile) {
      eligible.push(platform)
    }
  }

  if (discovered.length > 0) {
    registerMessagingPlatformSources(discovered)
  }

  return eligible.some(platform => messagingSessionSource(platform) !== null)
}

/** Whether the active gateway status snapshot reports any enabled/connected messaging platform. */
export const $messagingGatewayPlatformsEnabled = atom(false)

/** Per-scope configured+enabled messaging platform flag observed by Messaging Settings, keyed by
 *  `backendScopeKey(connectionId, profile)` so editing a non-active profile cannot leak onto the
 *  active sidebar's eligibility. */
export const $messagingConfiguredPlatformsByScope = atom<Record<string, boolean>>({})

/** Whether Messaging Settings observed any configured+enabled platform for the ACTIVE sidebar scope. */
export const $messagingConfiguredPlatformsEnabled = computed(
  [$messagingConfiguredPlatformsByScope, $apiRequestScope],
  (byScope, activeScope) => Boolean(byScope[backendScopeKey(activeScope.connectionId, activeScope.profile)])
)

export const $messagingPlatformsEnabled = computed(
  [$messagingGatewayPlatformsEnabled, $messagingConfiguredPlatformsEnabled],
  (gatewayEnabled, configuredEnabled) => gatewayEnabled || configuredEnabled
)

export function setMessagingGatewayPlatformsEnabled(enabled: boolean): void {
  if ($messagingGatewayPlatformsEnabled.get() !== enabled) {
    $messagingGatewayPlatformsEnabled.set(enabled)
  }
}

export function setMessagingConfiguredPlatformsEnabledForKey(scopeKey: string, enabled: boolean): void {
  const current = $messagingConfiguredPlatformsByScope.get()

  if (Boolean(current[scopeKey]) !== enabled) {
    $messagingConfiguredPlatformsByScope.set({ ...current, [scopeKey]: enabled })
  }
}

export function setMessagingConfiguredPlatformsEnabled(enabled: boolean, scope?: ProfileScope): void {
  setMessagingConfiguredPlatformsEnabledForKey(resolveSidebarMessagingScopeKey(scope), enabled)
}

// Reset the active gateway status flag on scope switch so one profile's live
// status snapshot cannot leak onto another profile while its fresh status loads.
let observedScope = backendScopeKey($apiRequestScope.get().connectionId, $apiRequestScope.get().profile)

$apiRequestScope.listen(next => {
  const nextScope = backendScopeKey(next.connectionId, next.profile)

  if (nextScope === observedScope) {
    return
  }

  observedScope = nextScope
  $messagingGatewayPlatformsEnabled.set(false)
})

function hasUnremovedMessagingRow(rows: readonly SessionInfo[], removed: ReadonlySet<string>): boolean {
  return rows.some(row => !row.hidden && !removed.has(row.id) && isMessagingSource(filedSource(row)))
}

/** True when ANY live, unremoved session pool contains messaging chat history
 *  (including after a platform has been disconnected, and while "Hide messaging chats" is on).
 *  Deliberately ignores cached `$messagingPlatformTotals`, which are only written on Load More
 *  and are not decremented when the last chat for a disconnected platform is deleted. */
export const $sidebarHasMessagingHistory = computed(
  [$messagingSessions, $sessions, $archivedSessions, $removedSessionIds, $discoveredMessagingSourcesVersion],
  (messaging, sessions, archived, removed) =>
    hasUnremovedMessagingRow(messaging, removed) ||
    hasUnremovedMessagingRow(sessions, removed) ||
    hasUnremovedMessagingRow(archived, removed)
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
  $messagingConfiguredPlatformsByScope.set({})
  $sidebarHideMessaging.set(false)
  resetDiscoveredMessagingSourcesForTests()
}
