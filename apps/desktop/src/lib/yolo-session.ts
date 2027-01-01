import { computed } from 'nanostores'

import { $gateway } from '@/store/gateway'
import { $activeSessionId, $yoloActive, setYoloActive } from '@/store/session'
import { $focusedSessionIsTile } from '@/store/session-focus'
import {
  $focusedRuntimeId,
  $focusedSessionState,
  $sessionStates,
  requestForOwnedSession,
  writeSessionState
} from '@/store/session-states'

export type GatewayRequester = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

/**
 * Toggle per-session YOLO (approval bypass) via gateway `config.set` — the same
 * session-scoped flag as the TUI's Shift+Tab. It does NOT touch the global
 * `approvals.mode` config, so CLI / TUI / cron behavior is unaffected.
 *
 * The flag lives on the session's OWNER, so the write is routed there;
 * `requestGateway` is only the ambient fallback for a session the ambient
 * gateway provably owns.
 *
 * Omit `enabled` to flip the chat's own flag: only its gateway knows the state
 * of a chat that is not in front (`$yoloActive` describes the front one).
 */
export async function setSessionYolo(
  requestGateway: GatewayRequester,
  sessionId: string,
  enabled?: boolean
): Promise<boolean> {
  const result = await requestForOwnedSession<{ value?: string }>(sessionId, requestGateway, 'config.set', {
    key: 'yolo',
    session_id: sessionId,
    ...(enabled === undefined ? {} : { value: enabled ? '1' : '0' })
  })

  const active = result?.value === '1'
  showSessionYolo(sessionId, active)

  return active
}

function showSessionYolo(sessionId: string, active: boolean): void {
  // The next transcript update copies the chat's cached value back over `$yoloActive`, so keep it current.
  writeSessionState(sessionId, state => ({ ...state, yolo: active }))

  // `$yoloActive` describes the chat in front (and arms the next new chat from a draft), so a
  // toggle for a chat in another pane must not touch it.
  if ($activeSessionId.get() === sessionId) {
    setYoloActive(active)
  }
}

/**
 * Read a chat's bypass from its own gateway. A gateway without the push neither tells a second window
 * about a `/yolo` nor, after a restart, reports a saved one in its snapshot; this read is right on both.
 * An answer that a newer toggle or event overtook is dropped.
 */
export async function syncSessionYolo(requestGateway: GatewayRequester, sessionId: string): Promise<void> {
  const known = () => $sessionStates.get()[sessionId]?.yolo
  const before = known()

  const result = await requestForOwnedSession<{ value?: string }>(sessionId, requestGateway, 'config.get', {
    key: 'yolo',
    session_id: sessionId
  })

  const active = result?.value === '1'

  if ((active || result?.value === '0') && known() === before && before !== active) {
    showSessionYolo(sessionId, active)
  }
}

/** The bypass state of the chat in front, which the status bar shows and the ⌘K row flips. A draft
 *  has no state of its own yet: `$yoloActive` is what its first message will run with. */
export const $frontChatYolo = computed(
  [$focusedSessionState, $focusedSessionIsTile, $yoloActive],
  (state, tile, armed): boolean => state?.yolo ?? (tile ? false : armed)
)

export const frontChatYolo = (): boolean => $frontChatYolo.get()

/**
 * Toggle GLOBAL YOLO (approval bypass) via gateway `config.set` with
 * `scope: 'global'`. This flips the persistent `approvals.mode` in config.yaml
 * between `off` (bypass on) and `manual` (bypass off), affecting every session,
 * the CLI, the TUI, and cron — and it survives restarts. Triggered by
 * Shift+clicking the status-bar zap.
 */
export async function setGlobalYolo(requestGateway: GatewayRequester, enabled: boolean): Promise<boolean> {
  const result = await requestGateway<{ value?: string }>('config.set', {
    key: 'yolo',
    scope: 'global',
    value: enabled ? '1' : '0'
  })

  const active = result?.value === '1'

  setYoloActive(active)

  return active
}

/**
 * Set YOLO to an explicit state from a surface that has no React context — the
 * ⌘K rows. `useSlashCommand` keeps its own `requestGateway` (it already holds
 * one, with the reconnect handling), so this reaches the active gateway
 * directly rather than growing a second requester abstraction.
 *
 * With no session yet the flag is armed locally; the session-create path
 * (use-session-actions) applies it on the first message, exactly as a bare
 * `/yolo` in a fresh draft does.
 */
export async function setYoloEnabled(enabled: boolean): Promise<boolean> {
  const tile = $focusedSessionIsTile.get()
  const sessionId = tile ? $focusedRuntimeId.get() : $activeSessionId.get()

  if (tile && !sessionId) {
    return false // Still loading: never fall back to the first tab's chat.
  }

  if (!sessionId) {
    setYoloActive(enabled)

    return enabled
  }

  const gateway = $gateway.get()

  if (!gateway) {
    throw new Error('Hermes gateway unavailable')
  }

  return setSessionYolo((method, params) => gateway.request(method, params), sessionId, enabled)
}
