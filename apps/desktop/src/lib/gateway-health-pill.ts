/**
 * Status-bar "backend health" pill. The serve/chat socket and the messaging
 * gateway are different processes; this derivation is the one place that
 * names them so the painted label cannot be read as "Discord is up".
 */

import type { DesktopBackendLiveness } from '@/global'
import { runtimeReadinessDisplay, type RuntimeReadinessResult } from '@/lib/runtime-readiness'

export interface GatewayHealthPillCopy {
  backend: string
  checking: string
  connecting: string
  messagingDegraded: (name: string) => string
  messagingStopped: string
  needsSetup: string
  offline: string
  ready: string
  restarting: string
  stopped?: string
  unavailable: string
  unreachable?: string
  unreachableTitle?: string
}

export interface GatewayHealthPlatform {
  state: string
}

export interface GatewayHealthPillInput {
  /** Out-of-band liveness of the local backend process when the socket is not open. */
  backendLiveness?: DesktopBackendLiveness | null
  connectionState: string
  copy: GatewayHealthPillCopy
  inferenceStatus: RuntimeReadinessResult | null
  messagingRunning?: boolean
  messagingState?: null | string
  platforms?: null | Record<string, GatewayHealthPlatform>
  restarting?: boolean
  /** A planned backend transition of the active profile (its sandbox
   *  starting, restarting or stopping): shown instead of offline/connecting. */
  transition?: null | string
}

export interface GatewayHealthPill {
  degraded: boolean
  detail: string
  label: string
  title?: string
}

const HEALTHY_PLATFORM_STATES = new Set(['connected'])
const IGNORED_PLATFORM_STATES = new Set(['disabled', 'not_configured', 'not configured'])

// Keep the "profile:" prefix a multiplexed gateway puts on secondary profiles'
// platforms: "whatsapp down" read as the user's own WhatsApp when it was another profile's.
function unhealthyPlatformNames(platforms: GatewayHealthPillInput['platforms']): string[] {
  return Object.entries(platforms || {})
    .filter(([, platform]) => {
      const state = (platform?.state || '').trim().toLowerCase()

      return Boolean(state) && !HEALTHY_PLATFORM_STATES.has(state) && !IGNORED_PLATFORM_STATES.has(state)
    })
    .map(([id]) => id)
}

function messagingWasConfigured(
  messagingState: GatewayHealthPillInput['messagingState'],
  platforms: GatewayHealthPillInput['platforms']
): boolean {
  const state = (messagingState || '').trim().toLowerCase()

  if (state === 'stopped' || state === 'startup_failed') {
    return true
  }

  return Object.keys(platforms || {}).length > 0
}

function messagingDetail(copy: GatewayHealthPillCopy, names: string[]): string {
  return names.length > 0 ? copy.messagingDegraded(names[0]!) : copy.messagingStopped
}

function inferenceDetail(copy: GatewayHealthPillCopy, inferenceStatus: RuntimeReadinessResult | null): string {
  return {
    checking: copy.checking,
    needs_setup: copy.needsSetup,
    ready: copy.ready,
    unavailable: copy.unavailable
  }[runtimeReadinessDisplay(inferenceStatus)]
}

function disconnectedHealth(
  copy: GatewayHealthPillCopy,
  backendLiveness: DesktopBackendLiveness | null
): { degraded: boolean; detail: string; title?: string } {
  if (backendLiveness?.state === 'alive' && copy.unreachable) {
    return { degraded: true, detail: copy.unreachable, title: copy.unreachableTitle }
  }

  if (backendLiveness?.state === 'stopped' && copy.stopped) {
    return { degraded: false, detail: copy.stopped }
  }

  return { degraded: false, detail: copy.offline }
}

export function statusBarGatewayHealth({
  backendLiveness = null,
  connectionState,
  copy,
  inferenceStatus,
  messagingRunning,
  messagingState,
  platforms,
  restarting = false,
  transition = null
}: GatewayHealthPillInput): GatewayHealthPill {
  const connectionOpen = connectionState === 'open'
  const connectionConnecting = connectionState === 'connecting'
  const downNames = unhealthyPlatformNames(platforms)

  const messagingDown =
    messagingWasConfigured(messagingState, platforms) && (messagingRunning === false || downNames.length > 0)

  if (transition) {
    return { degraded: false, detail: transition, label: copy.backend }
  }

  if (restarting) {
    return { degraded: false, detail: copy.restarting, label: copy.backend }
  }

  if (connectionOpen) {
    if (messagingDown) {
      const detail = messagingDetail(copy, downNames)

      return { degraded: true, detail, label: copy.backend, title: detail }
    }

    return { degraded: false, detail: inferenceDetail(copy, inferenceStatus), label: copy.backend }
  }

  if (connectionConnecting) {
    return { degraded: false, detail: copy.connecting, label: copy.backend }
  }

  return { ...disconnectedHealth(copy, backendLiveness), label: copy.backend }
}
