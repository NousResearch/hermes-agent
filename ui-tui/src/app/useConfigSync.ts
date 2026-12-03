import type { MouseTrackingMode } from '@hermes/ink'
import type { ConfigFullResponse, ConfigMtimeResponse, ReloadMcpResponse } from '@hermes/shared/gateway-types'
import { useEffect, useRef } from 'react'

import { resolveDetailsMode, resolveSections } from '../domain/details.js'
import type { GatewayClient } from '../gatewayClient.js'
import { resetTuiLocaleSync, syncTuiLocale } from '../i18n/loader.js'
import { t } from '../i18n/runtime.js'
import { DEFAULT_VOICE_RECORD_KEY, type ParsedVoiceRecordKey, parseVoiceRecordKey } from '../lib/platform.js'
import { $programResumeEnabled } from '../lib/programResume.js'
import { $programStatusEnabled } from '../lib/programStatus.js'
import { asRpcResult } from '../lib/rpc.js'

import { applyConfiguredTuiTheme } from './createGatewayEventHandler.js'
import {
  type BusyInputMode,
  DEFAULT_INDICATOR_STYLE,
  INDICATOR_STYLES,
  type IndicatorStyle,
  type StatusBarMode
} from './interfaces.js'
import { turnController } from './turnController.js'
import { getUiState, patchUiState } from './uiStore.js'

const STATUSBAR_ALIAS: Record<string, StatusBarMode> = {
  bottom: 'bottom',
  off: 'off',
  on: 'top',
  top: 'top'
}

export const normalizeStatusBar = (raw: unknown): StatusBarMode =>
  raw === false ? 'off' : typeof raw === 'string' ? (STATUSBAR_ALIAS[raw.trim().toLowerCase()] ?? 'top') : 'top'

// `display.status_bar.fields` — the SAME key the classic CLI bar honors
// (PR #98250). A non-empty list filters status-rule segments; missing/empty/
// malformed = null (user hasn't customized → show the default set). Unknown
// names pass through harmlessly — the renderer only tests membership.
export const normalizeStatusBarFields = (raw: unknown): null | ReadonlySet<string> => {
  if (!Array.isArray(raw) || raw.length === 0) {
    return null
  }

  const cleaned = raw.map(v => String(v).trim().toLowerCase()).filter(Boolean)

  return cleaned.length ? new Set(cleaned) : null
}

const BUSY_MODES = new Set<BusyInputMode>(['interrupt', 'queue', 'steer'])

// TUI defaults to `queue` even though the framework default
// (`hermes_cli/config.py`) is `interrupt`.  Rationale: in a full-screen
// TUI you're typically authoring the next prompt while the agent is
// still streaming, and an unintended interrupt loses work.  Set
// `display.busy_input_mode: interrupt` (or `steer`) explicitly to
// opt out per-config; CLI / messaging adapters keep their `interrupt`
// default unchanged.
const TUI_BUSY_DEFAULT: BusyInputMode = 'queue'

export const normalizeBusyInputMode = (raw: unknown): BusyInputMode => {
  if (typeof raw !== 'string') {
    return TUI_BUSY_DEFAULT
  }

  const v = raw.trim().toLowerCase() as BusyInputMode

  return BUSY_MODES.has(v) ? v : TUI_BUSY_DEFAULT
}

const INDICATOR_STYLE_SET: ReadonlySet<IndicatorStyle> = new Set(INDICATOR_STYLES)

export const normalizeIndicatorStyle = (raw: unknown): IndicatorStyle => {
  if (typeof raw !== 'string') {
    return DEFAULT_INDICATOR_STYLE
  }

  const v = raw.trim().toLowerCase() as IndicatorStyle

  return INDICATOR_STYLE_SET.has(v) ? v : DEFAULT_INDICATOR_STYLE
}

const FALSEY_MOUSE = new Set(['0', 'false', 'no', 'off'])
const TRUTHY_MOUSE_ALL = new Set(['1', 'true', 'yes', 'on', 'all', 'full', 'any'])
const hasOwn = (obj: object, key: PropertyKey) => Object.prototype.hasOwnProperty.call(obj, key)

// `display.inline_images`: YAML 1.1 reads a bare `off` as false; the quoted string means the same.
export const inlineImagesEnabled = (raw: unknown): boolean =>
  raw !== false &&
  String(raw ?? '')
    .trim()
    .toLowerCase() !== 'off'

// `display.mouse_tracking` accepts boolean (`true` ⇒ all modes, `false` ⇒ off)
// for back-compat, plus the string presets `off|wheel|buttons|all` (aliases:
// `on`/`full`/`any`/`1`/`true`/... → `all`; `0`/`false`/`no`/`off` → `off`).
// `wheel` enables 1000+1006 — scroll wheel + click only, no drag or hover,
// which silences tmux's "No image in clipboard" spam over the prompt row.
// `buttons` adds 1002 so terminal-side text selection drags still register.
// Legacy `tui_mouse` is honored only if `mouse_tracking` is absent.
export const normalizeMouseTracking = (display: {
  mouse_tracking?: unknown
  tui_mouse?: unknown
}): MouseTrackingMode => {
  const raw = hasOwn(display, 'mouse_tracking') ? display.mouse_tracking : display.tui_mouse

  if (raw === false || raw === 0) {
    return 'off'
  }

  if (raw === true || raw === undefined || raw === null) {
    return 'all'
  }

  if (typeof raw === 'number') {
    return 'all'
  }

  if (typeof raw !== 'string') {
    return 'all'
  }

  const v = raw.trim().toLowerCase()

  if (FALSEY_MOUSE.has(v)) {
    return 'off'
  }

  if (TRUTHY_MOUSE_ALL.has(v)) {
    return 'all'
  }

  if (v === 'wheel' || v === 'scroll') {
    return 'wheel'
  }

  if (v === 'buttons' || v === 'button' || v === 'click') {
    return 'buttons'
  }

  return 'all'
}

const MTIME_POLL_MS = 5000

const quietRpc = async <T extends Record<string, any> = Record<string, any>>(
  gw: GatewayClient,
  method: string,
  params: Record<string, unknown> = {}
): Promise<null | T> => {
  try {
    return asRpcResult<T>(await gw.request<T>(method, params))
  } catch {
    return null
  }
}

// ── MCP revision handshake ───────────────────────────────────────────
//
// The poll must not ack an MCP config revision until the server confirms it
// actually LOADED it. Advancing `accepted` before the reload succeeds loses
// revisions permanently: quietRpc collapses a failed reload to null, the
// next poll sees the same mcp_rev, and the new config never applies until
// an unrelated MCP edit. So `accepted` only moves on a confirmed reload —
// to the server's loaded_rev (what discovery actually read), falling back
// to the requested rev for older gateways. Retries are decoupled from
// mtime: every poll re-compares, so a transiently broken server heals.
//
// A refused revision backs off (doubling up to MCP_RETRY_MAX_MS) instead of
// retrying at poll rate: one parked MCP server made every open TUI re-send
// reload.mcp every 5 s forever, each a gateway WARNING and a full reconcile
// (#141769). A new revision retries at once.

const MCP_RETRY_BASE_MS = 5000
const MCP_RETRY_MAX_MS = 5 * 60_000

export interface McpRevState {
  /** Last revision the server CONFIRMED it loaded (or boot baseline). */
  accepted: string
  /** A reload RPC is outstanding — don't stack another every poll tick. */
  inFlight: boolean
  /** The revision whose reload was last refused, its consecutive refusals, and when it may retry. */
  refused?: { failures: number; rev: string; retryAt: number }
}

export const syncMcpReload = async (
  gw: GatewayClient,
  sid: string,
  nextMcpRev: string,
  state: McpRevState,
  onReloaded?: () => void,
  now: () => number = Date.now
): Promise<void> => {
  if (!nextMcpRev || nextMcpRev === state.accepted || state.inFlight) {
    return
  }

  const refused = state.refused?.rev === nextMcpRev ? state.refused : undefined

  if (refused && now() < refused.retryAt) {
    return
  }

  state.inFlight = true

  try {
    const r = await quietRpc<ReloadMcpResponse>(gw, 'reload.mcp', {
      confirm: true,
      rev: nextMcpRev,
      session_id: sid
    })

    if (r?.status === 'reloaded') {
      state.accepted = String(r.loaded_rev || nextMcpRev)
      state.refused = undefined
      onReloaded?.()
    } else {
      // Failure (null) or confirm_required: leave `accepted` unchanged so the
      // same revision retries, after a backoff.
      const failures = (refused?.failures ?? 0) + 1

      state.refused = {
        failures,
        rev: nextMcpRev,
        retryAt: now() + Math.min(MCP_RETRY_BASE_MS * 2 ** failures, MCP_RETRY_MAX_MS)
      }
    }
  } finally {
    state.inFlight = false
  }
}

const _voiceRecordKeyFromConfig = (cfg: ConfigFullResponse | null): ParsedVoiceRecordKey => {
  const raw = cfg?.config?.voice?.record_key

  return raw ? parseVoiceRecordKey(raw) : DEFAULT_VOICE_RECORD_KEY
}

const _pasteCollapseLinesFromConfig = (cfg: ConfigFullResponse | null): number => {
  if (!cfg?.config) {
    return 5
  }

  const raw = cfg.config.paste_collapse_threshold

  if (typeof raw === 'number' && Number.isFinite(raw) && raw >= 0) {
    return Math.round(raw)
  }

  if (typeof raw === 'string') {
    const n = parseInt(raw, 10)

    if (Number.isFinite(n) && n >= 0) {
      return n
    }
  }

  return 5
}

const _pasteCollapseCharsFromConfig = (cfg: ConfigFullResponse | null): number => {
  if (!cfg?.config) {
    return 2000
  }

  const raw = cfg.config.paste_collapse_char_threshold

  if (typeof raw === 'number' && Number.isFinite(raw) && raw >= 0) {
    return Math.round(raw)
  }

  if (typeof raw === 'string') {
    const n = parseInt(raw, 10)

    if (Number.isFinite(n) && n >= 0) {
      return n
    }
  }

  return 2000
}

/** Fetch ``config.get full`` and fan the result through ``applyDisplay``.
 *
 * Both initial hydration and live config refresh use this helper. Keeping
 * display hydration separate from MCP reload is load-bearing: rebuilding the
 * tool schema after a turn has started invalidates the prompt cache. */
export async function hydrateFullConfig(
  gw: GatewayClient,
  setBell: (v: boolean) => void,
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void,
  setBellOnPrompt?: (v: boolean) => void,
  scope?: { sid: string; isCurrent: () => boolean; signal?: AbortSignal }
): Promise<ConfigFullResponse | null> {
  const params = scope ? { session_id: scope.sid } : {}

  const [cfg, busy] = await Promise.all([
    quietRpc<ConfigFullResponse>(gw, 'config.get', { key: 'full', ...params }),
    gw.isCanonical && scope ? quietRpc(gw, 'config.get', { key: 'busy', ...params }) : null
  ])

  if ((scope && !scope.isCurrent()) || !cfg) {
    return null
  }

  // A transient read failure must preserve every last-good display value,
  // not only locale and voice.record_key. The mtime poll deliberately keeps
  // the previous revision in this case so the same edit is retried.
  applyDisplay(cfg, setBell, setVoiceRecordKey, setBellOnPrompt, !gw.isCanonical)

  if (gw.isCanonical && BUSY_MODES.has(busy?.value)) {
    patchUiState({ busyInputMode: busy!.value })
  }

  const loaded = await syncTuiLocale(gw, cfg.config?.display?.language, scope?.signal)

  return (scope && !scope.isCurrent()) || !loaded ? null : cfg
}

/** Refresh a changed config revision and acknowledge it only after the full
 * config payload was applied successfully. Keeping the old revision on failure
 * makes the next poll retry the same edit instead of waiting for another write. */
export async function syncConfigRevision(
  gw: GatewayClient,
  previousMtime: number,
  setBell: (v: boolean) => void,
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void,
  observedRevision?: ConfigMtimeResponse | null,
  setBellOnPrompt?: (v: boolean) => void,
  scope?: { sid: string; isCurrent: () => boolean; signal?: AbortSignal }
): Promise<number> {
  const revision =
    observedRevision === undefined
      ? await quietRpc<ConfigMtimeResponse>(gw, 'config.get', {
          key: 'mtime',
          ...(scope ? { session_id: scope.sid } : {})
        })
      : observedRevision

  const next = Number(revision?.mtime ?? 0)

  if (!next || next === previousMtime || (scope && !scope.isCurrent())) {
    return previousMtime
  }

  resetTuiLocaleSync()
  const cfg = await hydrateFullConfig(gw, setBell, setVoiceRecordKey, setBellOnPrompt, scope)

  return cfg ? next : previousMtime
}

export const applyDisplay = (
  cfg: ConfigFullResponse | null,
  setBell: (v: boolean) => void,
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void,
  setBellOnPrompt?: (v: boolean) => void,
  applyBusy = true
) => {
  if (!cfg) {
    return
  }

  const d = cfg?.config?.display ?? {}
  const approvals = cfg?.config?.approvals

  setBell(!!d.bell_on_complete)

  setBellOnPrompt?.(!!d.bell_on_prompt)

  // A failed read (cfg null) keeps the last known setting.
  if (cfg?.config) {
    $programResumeEnabled.set(d.program_resume !== false)
    $programStatusEnabled.set(d.program_status !== false)
  }

  applyConfiguredTuiTheme(d.tui_theme)

  if (setVoiceRecordKey) {
    setVoiceRecordKey(_voiceRecordKeyFromConfig(cfg))
  }

  patchUiState({
    battery: !!d.battery,
    ...(applyBusy ? { busyInputMode: normalizeBusyInputMode(d.busy_input_mode) } : {}),
    compact: !!d.tui_compact,
    // Fail safe: only YAML boolean false disables the prompt. A transient
    // config RPC failure (cfg=null) preserves the last known policy instead
    // of silently changing approval behavior until the next successful poll.
    destructiveSlashConfirm: approvals?.destructive_slash_confirm !== false,
    detailsMode: resolveDetailsMode(d),
    detailsModeCommandOverride: false,
    focusView: !!d.focus_view,
    indicatorStyle: normalizeIndicatorStyle(d.tui_status_indicator),
    inlineDiffs: d.inline_diffs !== false,
    inlineImages: inlineImagesEnabled(d.inline_images),
    mouseTracking: normalizeMouseTracking(d),
    pasteCollapseLines: _pasteCollapseLinesFromConfig(cfg),
    pasteCollapseChars: _pasteCollapseCharsFromConfig(cfg),
    sections: resolveSections(d.sections),
    showReasoning: !!d.show_reasoning,
    statusBar: normalizeStatusBar(d.tui_statusbar),
    statusBarFields: normalizeStatusBarFields(d.status_bar?.fields),
    streaming: d.streaming !== false,
    // The SAME key that stamps [HH:MM] on classic-CLI labels (#41531) —
    // no separate TUI knob.
    timestamps: d.timestamps === true
  })
}

/** T9: on the shared owner the voice bit is the session's gateway `/voice` mode (`config.get
 *  key=voice`), not the owner process's HERMES_VOICE env, which Ink's own env never reflected. */
export const hydrateVoiceMode = async (
  gw: GatewayClient,
  setVoiceEnabled: (v: boolean) => void,
  scope: { isCurrent: () => boolean; sid: string }
) => {
  if (!gw.isCanonical) {
    return
  }

  const r = await quietRpc<{ value?: string }>(gw, 'config.get', { key: 'voice', session_id: scope.sid })

  if (r && scope.isCurrent()) {
    setVoiceEnabled(r.value === 'voice_only' || r.value === 'all')
  }
}

export function useConfigSync({
  gw,
  setBellOnComplete,
  setBellOnPrompt,
  setVoiceEnabled,
  setVoiceRecordKey,
  sid
}: UseConfigSyncOptions) {
  const mtimeRef = useRef(0)
  const syncInFlightRef = useRef(false)
  const mcpRevRef = useRef<McpRevState>({ accepted: '', inFlight: false })

  useEffect(() => {
    if (!sid) {
      return
    }

    // Keep startup cheap: voice.toggle status probes optional audio/STT deps and
    // can run long enough to delay prompt.submit on the single stdio RPC pipe.
    // Environment flags are enough to initialize the UI bit; the heavier status
    // check still runs when the user opens /voice.
    mtimeRef.current = 0
    mcpRevRef.current = { accepted: '', inFlight: false }
    setVoiceEnabled(process.env.HERMES_VOICE === '1')
    const controller = new AbortController()

    const scope = {
      sid,
      signal: controller.signal,
      isCurrent: () => !controller.signal.aborted && getUiState().sid === sid
    }

    void hydrateVoiceMode(gw, setVoiceEnabled, scope)

    syncInFlightRef.current = true
    void (async () => {
      const revision = await quietRpc<ConfigMtimeResponse>(gw, 'config.get', { key: 'mtime', session_id: sid })

      if (!scope.isCurrent()) {
        return
      }

      const cfg = await hydrateFullConfig(gw, setBellOnComplete, setVoiceRecordKey, setBellOnPrompt, scope)

      if (scope.isCurrent()) {
        mcpRevRef.current.accepted = String(revision?.mcp_rev ?? '')

        if (cfg) {
          mtimeRef.current = Number(revision?.mtime ?? 0)
        }
      }
    })().finally(() => {
      if (scope.isCurrent()) {
        syncInFlightRef.current = false
      }
    })

    return () => {
      controller.abort()
      syncInFlightRef.current = false
    }
  }, [gw, setBellOnComplete, setBellOnPrompt, setVoiceEnabled, setVoiceRecordKey, sid])

  useEffect(() => {
    if (!sid) {
      return
    }

    const controller = new AbortController()

    const scope = {
      sid,
      signal: controller.signal,
      isCurrent: () => !controller.signal.aborted && getUiState().sid === sid
    }

    const id = setInterval(() => {
      if (syncInFlightRef.current) {
        return
      }

      syncInFlightRef.current = true
      void (async () => {
        const revision = await quietRpc<ConfigMtimeResponse>(gw, 'config.get', { key: 'mtime', session_id: sid })

        if (!scope.isCurrent() || !revision) {
          return
        }

        const nextMcpRev = String(revision.mcp_rev ?? '')

        if (!mtimeRef.current && nextMcpRev && !mcpRevRef.current.accepted) {
          // Seed the baseline after a transient startup read failure. The
          // current revision is already loaded by the gateway, so it must not
          // be mistaken for a new MCP edit.
          mcpRevRef.current.accepted = nextMcpRev
        } else if (nextMcpRev && !gw.isCanonical) {
          void syncMcpReload(gw, sid, nextMcpRev, mcpRevRef.current, () => {
            if (scope.isCurrent()) {
              turnController.pushActivity(t('status.mcpReloaded'))
            }
          })
        }

        const next = await syncConfigRevision(
          gw,
          mtimeRef.current,
          setBellOnComplete,
          setVoiceRecordKey,
          revision,
          setBellOnPrompt,
          scope
        )

        if (scope.isCurrent()) {
          mtimeRef.current = next
        }
      })().finally(() => {
        if (scope.isCurrent()) {
          syncInFlightRef.current = false
        }
      })
    }, MTIME_POLL_MS)

    return () => {
      controller.abort()
      clearInterval(id)
      syncInFlightRef.current = false
    }
  }, [gw, setBellOnComplete, setBellOnPrompt, setVoiceRecordKey, sid])
}

export interface UseConfigSyncOptions {
  gw: GatewayClient
  setBellOnComplete: (v: boolean) => void
  setBellOnPrompt?: (v: boolean) => void
  setVoiceEnabled: (v: boolean) => void
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void
  sid: null | string
}
