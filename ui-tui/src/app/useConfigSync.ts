import type { MouseTrackingMode } from '@hermes/ink'
import type { ReloadMcpResult } from '@hermes/shared/gateway-events'
import type { ConfigFullResponse, ConfigMtimeResponse } from '@hermes/shared/gateway-types'
import { useEffect, useRef } from 'react'

import { DEFAULT_PASTE_COLLAPSE_CHARS, DEFAULT_PASTE_COLLAPSE_LINES } from '../config/limits.js'
import { resolveDetailsMode, resolveSections } from '../domain/details.js'
import type { GatewayClient } from '../gatewayClient.js'
import { syncTuiLocale } from '../i18n/loader.js'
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

// `display.tui_widget_refresh_ms` — host-suggested ambient widget soft-tick
// period in ms. Missing / unparseable / negative falls back to the 30s default
// so a typo cannot freeze the dock; an explicit 0 turns the host suggestion
// off (widgets keep polling their own network cadence). Positive values below
// the 1s floor clamp up to 1000 so a value-only tick cannot thrash the strip.
const WIDGET_REFRESH_DEFAULT_MS = 30_000
const WIDGET_REFRESH_MIN_MS = 1_000

export const normalizeWidgetRefreshMs = (raw: unknown): number => {
  if (raw === 0 || raw === '0') {
    return 0
  }

  const ms = typeof raw === 'string' ? Number(raw.trim()) : raw

  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms <= 0) {
    return WIDGET_REFRESH_DEFAULT_MS
  }

  return Math.max(WIDGET_REFRESH_MIN_MS, Math.floor(ms))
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
    const r = await quietRpc<ReloadMcpResult>(gw, 'reload.mcp', {
      confirm: true,
      rev: nextMcpRev,
      session_id: sid
    })

    if (r?.status === 'reloaded') {
      // An empty `loaded_rev` is the gateway saying the config moved on every pass, so no revision is
      // known to be loaded: keep `accepted` and the next tick asks again. An absent one is the rev asked for.
      if (r.loaded_rev !== '') {
        state.accepted = String(r.loaded_rev ?? nextMcpRev)
      }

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
    return DEFAULT_PASTE_COLLAPSE_LINES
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

  return DEFAULT_PASTE_COLLAPSE_LINES
}

const _pasteCollapseCharsFromConfig = (cfg: ConfigFullResponse | null): number => {
  if (!cfg?.config) {
    return DEFAULT_PASTE_COLLAPSE_CHARS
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

  return DEFAULT_PASTE_COLLAPSE_CHARS
}

/** Fetch ``config.get full`` and fan the result through ``applyDisplay``.
 *
 * Extracted so the mtime-reload path can be exercised by the test
 * suite without a React runtime (Copilot round-12 review on #19835).
 * Both the initial hydration and the mtime poller use this shared
 * helper, so a regression in the fetch/apply plumbing now fails the
 * useConfigSync tests instead of only being visible at runtime. */
export async function hydrateFullConfig(
  gw: GatewayClient,
  setBell: (v: boolean) => void,
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void,
  setBellOnPrompt?: (v: boolean) => void,
  scope?: { sid: string; isCurrent: () => boolean }
): Promise<ConfigFullResponse | null> {
  const params = scope ? { session_id: scope.sid } : {}

  const [cfg, busy] = await Promise.all([
    quietRpc<ConfigFullResponse>(gw, 'config.get', { key: 'full', ...params }),
    gw.isCanonical && scope ? quietRpc(gw, 'config.get', { key: 'busy', ...params }) : null
  ])

  if (scope && !scope.isCurrent()) {
    return null
  }

  applyDisplay(cfg, setBell, setVoiceRecordKey, setBellOnPrompt, !gw.isCanonical)

  if (gw.isCanonical && BUSY_MODES.has(busy?.value)) {
    patchUiState({ busyInputMode: busy!.value })
  }

  // Same fail-safe as the voice key: a null config (transient RPC failure)
  // keeps the last language rather than snapping back to English.
  if (cfg) {
    void syncTuiLocale(gw, cfg.config?.display?.language)
  }

  return cfg
}

export const applyDisplay = (
  cfg: ConfigFullResponse | null,
  setBell: (v: boolean) => void,
  setVoiceRecordKey?: (v: ParsedVoiceRecordKey) => void,
  setBellOnPrompt?: (v: boolean) => void,
  applyBusy = true
) => {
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

  // Only push the voice record key when the RPC actually returned a
  // config payload. ``quietRpc()`` collapses failures to ``null``; if we
  // reset the cached shortcut on every null we would clobber a custom
  // binding after one transient RPC error until the next config edit
  // (Copilot round-8 review on #19835). The mtime-poll loop advances
  // ``mtimeRef`` before this call, so staying silent on null preserves
  // the last-good state and lets the next successful poll refresh it.
  if (setVoiceRecordKey && cfg) {
    setVoiceRecordKey(_voiceRecordKeyFromConfig(cfg))
  }

  patchUiState({
    battery: !!d.battery,
    ...(applyBusy ? { busyInputMode: normalizeBusyInputMode(d.busy_input_mode) } : {}),
    compact: !!d.tui_compact,
    // Fail safe: only YAML boolean false disables the prompt. A transient
    // config RPC failure (cfg=null) preserves the last known policy instead
    // of silently changing approval behavior until the next successful poll.
    ...(cfg ? { destructiveSlashConfirm: approvals?.destructive_slash_confirm !== false } : {}),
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
    timestamps: d.timestamps === true,
    widgetRefreshMs: normalizeWidgetRefreshMs(d.tui_widget_refresh_ms)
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
  const mcpRevRef = useRef<McpRevState>({ accepted: '', inFlight: false })

  useEffect(() => {
    if (!sid) {
      return
    }

    let active = true
    const scope = { sid, isCurrent: () => active && getUiState().sid === sid }

    // Keep startup cheap: voice.toggle status probes optional audio/STT deps and
    // can run long enough to delay prompt.submit on the single stdio RPC pipe.
    // Environment flags are enough to initialize the UI bit; the heavier status
    // check still runs when the user opens /voice.
    setVoiceEnabled(process.env.HERMES_VOICE === '1')
    void hydrateVoiceMode(gw, setVoiceEnabled, scope)
    quietRpc<ConfigMtimeResponse>(gw, 'config.get', { key: 'mtime', session_id: sid }).then(r => {
      if (!scope.isCurrent()) {return}
      mtimeRef.current = Number(r?.mtime ?? 0)
      // Seed the MCP revision baseline too: after a normal boot mtime is
      // already non-zero, so the poller's baseline branch never runs, and an
      // unset baseline would make the FIRST cosmetic write (mtime bump, same
      // mcp_rev) look like an MCP change and fire a needless reload.mcp.
      mcpRevRef.current.accepted = String(r?.mcp_rev ?? '')
    })
    void hydrateFullConfig(gw, setBellOnComplete, setVoiceRecordKey, setBellOnPrompt, scope)

    return () => {
      active = false
    }
  }, [gw, setBellOnComplete, setBellOnPrompt, setVoiceEnabled, setVoiceRecordKey, sid])

  useEffect(() => {
    if (!sid) {
      return
    }

    let active = true
    const scope = { sid, isCurrent: () => active && getUiState().sid === sid }

    const id = setInterval(() => {
      quietRpc<ConfigMtimeResponse>(gw, 'config.get', { key: 'mtime', session_id: sid }).then(r => {
        if (!scope.isCurrent()) {return}
        const next = Number(r?.mtime ?? 0)
        const nextMcpRev = String(r?.mcp_rev ?? '')

        if (!mtimeRef.current) {
          if (next) {
            mtimeRef.current = next
            mcpRevRef.current.accepted = nextMcpRev
          }

          return
        }

        // Reload MCP only when the MCP-relevant config actually changed.
        // Cosmetic writes (/skin, /statusbar, /theme) bump mtime constantly;
        // reconnecting every MCP server for those costs seconds and made
        // skin switching feel glacial. The handshake runs on EVERY poll tick
        // (not just mtime changes) so a failed reload retries until the
        // server confirms the revision was loaded.
        if (nextMcpRev) {
          void syncMcpReload(gw, sid, nextMcpRev, mcpRevRef.current, () =>
            turnController.pushActivity(t('status.mcpReloaded'))
          )
        }

        if (!next || next === mtimeRef.current) {
          return
        }

        mtimeRef.current = next

        // Older gateways don't send mcp_rev — fall back to
        // reload-on-any-change there (no ack tracking possible).
        if (!nextMcpRev) {
          void quietRpc<ReloadMcpResult>(gw, 'reload.mcp', { session_id: sid, confirm: true }).then(
            r => r && turnController.pushActivity(t('status.mcpReloaded'))
          )
        }

        void hydrateFullConfig(gw, setBellOnComplete, setVoiceRecordKey, setBellOnPrompt, scope)
      })
    }, MTIME_POLL_MS)

    return () => {
      active = false
      clearInterval(id)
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
