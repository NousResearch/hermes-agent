import { isGatewayReauthRequired, LOCAL_CONNECTION_ID, reconnectBackoffDelayMs } from '@hermes/shared'

import type { HermesConnection } from '@/global'
import {
  BrowserApiError,
  BrowserNetworkError,
  BrowserReauthRequiredError,
  BrowserTimeoutError
} from '@/lib/browser-transport'
import { resolveDesktopGatewayWsUrl } from '@/lib/gateway-ws-url'
import { hasBrowserHostBootstrap, isBrowserHostedDesktop } from '@/lib/platform'
import { RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'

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

  return withTimeout(
    resolveDesktopGatewayWsUrl(desktop, connection),
    RECONNECT_ATTEMPT_TIMEOUT_MS,
    'Timed out minting the gateway WebSocket URL'
  )
}

export interface BootRetryDecisionInput {
  attempt: number
  bootFailureIsRetryable: () => Promise<boolean>
  connection: Pick<HermesConnection, 'connectionId' | 'registryScoped'> | null
  defaultBaseDelayMs: number
  error: unknown
  maxAttempts: number
  now?: number
  signal?: AbortSignal
  stage: BootStage
  startedAt: number | null
}

export type BootRetryDecision = { delayMs: number; retry: true } | { retry: false }

export async function decideBootRetry(input: BootRetryDecisionInput): Promise<BootRetryDecision> {
  if (input.signal?.aborted || input.attempt >= input.maxAttempts) {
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
      delayMs: reconnectBackoffDelayMs(input.attempt, { baseDelayMs: input.defaultBaseDelayMs }),
      retry: true
    }
  }

  return { retry: false }
}
