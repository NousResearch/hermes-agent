import { hermesApi, hermesApiAs } from '@/api/client'
import type { ResolvedOwner } from '@/hermes'
import { runtimeTranslations } from '@/i18n/runtime'
import { isBrowserHostedDesktop } from '@/lib/platform'

/** How long a take waits to learn whether its agent has speech-to-text on, reaching that agent's
 *  gateway included: over SSH every read first checks the tunnel and fetches two tickets from the
 *  other machine, seconds on a slow link. A dead or stalled gateway must not hold the take longer. */
export const STT_GATE_TIMEOUT_MS = 10_000

/** How long the gateway itself has to answer: Electron counts it once the connection is ready.
 *  A browser counts the whole trip, so the Webapp gives its request the full wait. */
const STT_ANSWER_TIMEOUT_MS = 3_000

/** `unchecked`: the config read failed or missed the deadline. Never treated as on. */
export type SttGate = 'off' | 'on' | 'unchecked'

// utils/env.py `TRUTHY_STRINGS`: the backend's `is_stt_enabled` reads `stt.enabled` this way.
const TRUTHY_STRINGS = new Set(['1', 'on', 'true', 'yes'])

function sttEnabledIn(config: unknown): boolean | null {
  if (!config || typeof config !== 'object') {
    return null
  }

  const value = (config as { stt?: { enabled?: unknown } | null }).stt?.enabled

  if (value === undefined || value === null) {
    return true
  }

  return typeof value === 'string' ? TRUTHY_STRINGS.has(value.trim().toLowerCase()) : Boolean(value)
}

/** Whether speech-to-text is on, read fresh for this take: a value remembered from an earlier
 *  read can be stale (the switch was flipped since), so nothing cached decides. */
export async function readSttGate(
  readConfig: () => Promise<unknown>,
  timeoutMs: number = STT_GATE_TIMEOUT_MS
): Promise<SttGate> {
  let timer: ReturnType<typeof setTimeout> | undefined

  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error('stt gate timed out')), timeoutMs)
  })

  try {
    const enabled = sttEnabledIn(await Promise.race([readConfig(), deadline]))

    return enabled === null ? 'unchecked' : enabled ? 'on' : 'off'
  } catch {
    return 'unchecked'
  } finally {
    clearTimeout(timer)
  }
}

/** The gate for one recording's owner (the agent whose chat it belongs to, not the profile the
 *  app's socket serves); no owner reads the active scope. */
export function readOwnerSttGate(owner?: ResolvedOwner): Promise<SttGate> {
  const timeoutMs = isBrowserHostedDesktop() ? STT_GATE_TIMEOUT_MS : STT_ANSWER_TIMEOUT_MS
  const request = { path: '/api/config', timeoutMs }

  return readSttGate(() => (owner ? hermesApiAs<unknown>(owner, request) : hermesApi<unknown>(request)))
}

/** Every transcription runs through here first: client-direct, relay and live streaming alike.
 *  Off refuses with the disabled message; a read that fails or times out refuses too (fail
 *  closed), since the switch may have been turned off since anything we remember. */
export async function assertOwnerSttEnabled(
  owner?: ResolvedOwner,
  copy: { sttCheckFailed: string; sttDisabled: string } = runtimeTranslations().desktop
): Promise<void> {
  const gate = await readOwnerSttGate(owner)

  if (gate === 'off') {
    throw new Error(copy.sttDisabled)
  }

  if (gate === 'unchecked') {
    throw new Error(copy.sttCheckFailed)
  }
}
