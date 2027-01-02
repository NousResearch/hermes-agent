import { isGatewayReauthRequired, LOCAL_CONNECTION_ID, reconnectBackoffDelayMs, updatingMachine } from '@hermes/shared'

import type { HermesConnection } from '@/global'
import {
  BrowserApiError,
  BrowserNetworkError,
  BrowserReauthRequiredError,
  BrowserTimeoutError
} from '@/lib/browser-transport'
import { resolveDesktopGatewayWsUrl } from '@/lib/gateway-ws-url'
import { hasBrowserHostBootstrap, isBrowserHostedDesktop } from '@/lib/platform'
import { BACKEND_BOOT_WAIT_TIMEOUT_MS, RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'

// Bounded self-heal for a failed REMOTE boot (#82679): main classifies every
// fault it can see (via getBootProgress().retryable); the renderer adds the one
// it cannot — a valid remote WebSocket dial that fails before becoming usable.
// The renderer re-attempts the whole boot with the same full-jitter backoff the
// post-boot reconnect loop uses, up to this many attempts. Retries are bounded
// and end in the real recovery affordance (the boot-failure overlay with
// Retry / Settings), never an infinite spinner. Local failures and confirmed
// reauth rejections never enter this loop.
const BOOT_RETRY_MAX_ATTEMPTS = 5
// Base delay for boot retries. Deliberately slower than the socket reconnect
// loop's 300ms: each attempt may rebuild an SSH master + remote dashboard.
const BOOT_RETRY_BASE_DELAY_MS = 2_000
// An SSH machine's update takes minutes and only its end matters: a steady redial.
const MACHINE_UPDATING_RETRY_MS = 5_000

export const WEBAPP_BOOT_RETRY_BASE_DELAY_MS = 500
export const WEBAPP_BOOT_RETRY_CAP_MS = 4_000
export const WEBAPP_BOOT_RETRY_MAX_ELAPSED_MS = 60_000

const RETRYABLE_WEBAPP_MINT_STATUSES = new Set([502, 503, 504])

export type BootStage = 'connected' | 'dialing' | 'minting' | 'resolving'

export function isBrowserHostedServingBoot(
  connection: Pick<HermesConnection, 'connectionId' | 'registryScoped'> | null
): boolean {
  if (!isBrowserHostedDesktop() && !hasBrowserHostBootstrap()) {
    return false
  }

  return (
    Boolean(connection) &&
    !connection!.registryScoped &&
    (!connection!.connectionId || connection!.connectionId === LOCAL_CONNECTION_ID)
  )
}

export function isRetryableWebappMintError(error: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted || isGatewayReauthRequired(error) || error instanceof BrowserReauthRequiredError) {
    return false
  }

  if (error instanceof BrowserTimeoutError || error instanceof BrowserNetworkError) {
    return true
  }

  return error instanceof BrowserApiError && RETRYABLE_WEBAPP_MINT_STATUSES.has(error.status)
}

export function mintBootGatewayWsUrl(
  desktop: Window['hermesDesktop'],
  connection: HermesConnection,
  signal: AbortSignal
): Promise<string> {
  if (isBrowserHostedServingBoot(connection)) {
    // browserFetch owns the single aborting 20s deadline; an outer withTimeout would race it without aborting fetch.
    return resolveDesktopGatewayWsUrl(desktop, connection, { signal })
  }

  // The first local mint can still be bringing the runtime up: main resolves it again for the ticket
  // helper, with its own slow cold-start probes. That is boot work, so it gets the boot budget. A local
  // boot failure is not auto-retried, so the short budget went straight to the recovery screen.
  return withTimeout(
    resolveDesktopGatewayWsUrl(desktop, connection),
    connection.mode === 'remote' ? RECONNECT_ATTEMPT_TIMEOUT_MS : BACKEND_BOOT_WAIT_TIMEOUT_MS,
    'Timed out minting the gateway WebSocket URL'
  )
}

export interface BootRetryDecisionInput {
  attempt: number
  bootFailureIsRetryable: () => Promise<boolean>
  connection: Pick<HermesConnection, 'connectionId' | 'registryScoped'> | null
  defaultBaseDelayMs?: number
  error: unknown
  maxAttempts?: number
  now?: number
  signal?: AbortSignal
  stage: BootStage
  startedAt: number | null
}

export type BootRetryDecision = { delayMs: number; retry: true } | { retry: false }

export async function decideBootRetry(input: BootRetryDecisionInput): Promise<BootRetryDecision> {
  // An update ends by itself and can take many minutes: wait it out instead of spending the attempts.
  if (!input.signal?.aborted && updatingMachine(input.error)) {
    return { delayMs: MACHINE_UPDATING_RETRY_MS, retry: true }
  }

  if (input.signal?.aborted || input.attempt >= (input.maxAttempts ?? BOOT_RETRY_MAX_ATTEMPTS)) {
    return { retry: false }
  }

  if (isBrowserHostedServingBoot(input.connection)) {
    const canRetryStage =
      (input.stage === 'minting' && isRetryableWebappMintError(input.error, input.signal)) ||
      (input.stage === 'dialing' && !isGatewayReauthRequired(input.error))

    if (!canRetryStage) {
      return { retry: false }
    }

    const elapsed = input.startedAt === null ? 0 : Math.max(0, (input.now ?? Date.now()) - input.startedAt)

    const delayMs = reconnectBackoffDelayMs(input.attempt, {
      baseDelayMs: WEBAPP_BOOT_RETRY_BASE_DELAY_MS,
      capMs: WEBAPP_BOOT_RETRY_CAP_MS
    })

    if (elapsed >= WEBAPP_BOOT_RETRY_MAX_ELAPSED_MS || elapsed + delayMs >= WEBAPP_BOOT_RETRY_MAX_ELAPSED_MS) {
      return { retry: false }
    }

    return { delayMs, retry: true }
  }

  if (input.stage === 'dialing' || (await input.bootFailureIsRetryable())) {
    return {
      delayMs: reconnectBackoffDelayMs(input.attempt, {
        baseDelayMs: input.defaultBaseDelayMs ?? BOOT_RETRY_BASE_DELAY_MS
      }),
      retry: true
    }
  }

  return { retry: false }
}
