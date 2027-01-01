import { execFile } from 'child_process'

import { forceRedraw, onTerminalBackground, onTerminalBackgroundChange, onTerminalForeground } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import { relativeLuminance } from '@hermes/shared/color'
import type { MessageDeltaPayload, SubagentStatus, Usage } from '@hermes/shared/gateway-events'
import type {
  AnyGatewayEvent,
  ConfigFullResponse,
  DelegationStatusResponse,
  GatewaySkin,
  SessionInfo,
  SessionMostRecentResponse
} from '@hermes/shared/gateway-types'
import type { UsageLimit } from '@hermes/shared/plan-usage'

import { STARTUP_IMAGE, STARTUP_QUERY } from '../config/env.js'
import { STREAM_BATCH_MS } from '../config/timing.js'
import { buildSetupRequiredSections, setupRequiredTitle } from '../content/setup.js'
import { mergeUsage, usageFromTick } from '../domain/usage.js'
import { t } from '../i18n/runtime.js'
import { billingDialogCopy, usageLimitDialog } from '../lib/billingDialog.js'
import { type ImageAttachment, stageImagePath } from '../lib/imageAttachments.js'
import { isTodoDone } from '../lib/liveProgress.js'
import { openExternalUrl } from '../lib/openExternalUrl.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import { topLevelSubagents } from '../lib/subagentTree.js'
import { isPaintableHex, setTerminalBackground, setTerminalForeground } from '../lib/terminalModes.js'
import { formatAbandonedClarify, formatToolCall } from '../lib/text.js'
import { bootSeededPin, invalidateBootBackground, writeBootTheme } from '../lib/themeBoot.js'
import { defaultThemeForCurrentBackground, fromSkin, skinIsLight, type Theme, themeToneHex } from '../theme.js'
import type { Msg, SubagentProgress } from '../types.js'

import { applyConnectionRequest, applyConnectionUpdate } from './connectionOperationStore.js'
import { applyDelegationStatus, getDelegationState } from './delegationStore.js'
import { createBillingVerificationPresenter, createFreeTierChallengePresenter } from './gatewayBrowserLinks.js'
import {
  fenceLifecycleEvent,
  isGenericErrorEvent,
  openCanonicalApproval,
  openCanonicalClarify,
  settleSharedPrompt
} from './gatewayCanonicalEvents.js'
import { reportGatewayStartTimeout } from './gatewayStartTimeout.js'
import type { GatewayEventHandlerContext, NoticeLevel } from './interfaces.js'
import { applyControlSnapshot } from './loopStatus.js'
import { getOverlayState, patchOverlayState, SENSITIVE_PROMPTS } from './overlayStore.js'
import { takePastes } from './pasteStore.js'
import { markBubbleShown, newlyStartedRows } from './pendingBubbles.js'
import { flashGoodVibes, flashPet } from './petFlashStore.js'
import { notePromptSuggestionFrame } from './promptSuggestionStore.js'
import { createProviderAuthHealthHandler } from './providerAuthHealth.js'
import { forgetServerRequest } from './serverRequestStore.js'
import { noteCanonicalCompletion } from './slash/canonicalSessionCommands.js'
import {
  mutateCanonicalSession,
  openModelConfirmation,
  switchCanonicalModel
} from './slash/canonicalSessionControls.js'
import { loadSlashCatalog, refreshSlashCatalogOnSkillsChange } from './slashCatalog.js'
import { reportStartupLatency } from './startupLatency.js'
import { markNextSubmitVoice } from './submissionCore.js'
import { captureDestination, isCurrentDestination } from './submissionDestination.js'
import { turnController } from './turnController.js'
import { getTurnState } from './turnStore.js'
import { getUiState, patchUiState } from './uiStore.js'
import {
  backendReconnecting,
  describeRpcError,
  describeTurnFailure,
  isBareErrorText,
  markFailureNoAnswer,
  promptTimeoutNotice,
  stderrLooksLikeProblem,
  stderrProblemActivity
} from './userMessages.js'
import { writeActiveSessionFile } from './useSessionLifecycle.js'
import { handleVoiceCapture } from './voicePartialStore.js'
import { readReplyAloud } from './voiceReadAloud.js'
import { isWakeUserDisabled } from './wakeState.js'

const NO_PROVIDER_RE = /\bNo (?:LLM|inference) provider configured\b/i

const NOTICE_LEVELS: readonly NoticeLevel[] = ['error', 'info', 'success', 'warn']
const isNoticeLevel = (value: unknown): value is NoticeLevel => NOTICE_LEVELS.includes(value as NoticeLevel)

type VoiceSubmitMode = 'direct' | 'draft'

const normalizeVoiceSubmitMode = (value: unknown): VoiceSubmitMode =>
  typeof value === 'string' && value.trim().toLowerCase() === 'draft' ? 'draft' : 'direct'

// Shallow-compare Usage to avoid creating a new object reference when values
// haven't changed. A fresh reference on every streaming event forces every
// $uiState subscriber (including the status rule) to re-render, which showed
// up as per-delta status-bar flicker on iTerm2 (#41480). The comparator
// iterates the union of keys generically so a future Usage field (e.g.
// active_subagents, consumed by the status rule's subagent segment) can never
// be silently dropped from the comparison.
export const usageChanged = (prev: Usage, next: Usage): boolean => {
  const keys = new Set([...Object.keys(prev), ...Object.keys(next)]) as Set<keyof Usage>

  for (const key of keys) {
    if (prev[key] !== next[key]) {
      return true
    }
  }

  return false
}

export const mergeUsageStable = (prev: Usage, patch: Partial<Usage> | undefined): Usage => {
  if (!patch) {
    return prev
  }

  // A complete payload drops the plan gauge / cache end it no longer carries (`mergeUsage`).
  const merged = mergeUsage(prev, patch) as Usage

  return usageChanged(prev, merged) ? merged : prev
}

// Events whose payload text is printed as one system line in the transcript.
// review.summary: the self-improvement background review's persistent summary
// of what it saved to memory/skills, so it never gets lost to a transient
// status flash (Python-side already formats it as "💾 Self-improvement
// review: …"). plugin.card: a plugin posted a card (ctx.post_card, no model
// turn); the terminal shows its text.
const SYSTEM_LINE_EVENTS: ReadonlySet<string> = new Set(['review.summary', 'plugin.card'])

// The turn's warning line; a reply the store did not take also marks the session for the shell
// epilogue (no resume command). Sticky: the next turn reloads history from the store, so a lost
// reply never comes back.
const noteCompletionWarning = (payload?: { unsaved?: null | string; warning?: null | string } | null) => {
  if (payload?.warning) {
    turnController.pushActivity(payload.warning, 'warn')
  }

  if (payload?.unsaved) {
    writeActiveSessionFile(getUiState().storedSid, undefined, payload.unsaved)
  }
}

const statusFromBusy = () => (getUiState().busy ? 'running…' : 'ready')

// The last gateway skin, kept so the theme can be re-derived when the OSC-11
// background answer arrives after (or without) gateway.ready.
let lastSkin: GatewaySkin | null = null

const themeForSkin = (s: GatewaySkin) => {
  // Polarity overrides OVERLAY the base palette, they don't replace it: a skin
  // can ship a fills-only `light_colors` (flip the dark navy menu/status fills
  // to light on a light terminal) while its vivid foreground golds keep coming
  // from `colors` and render raw through fromSkin's shim. A full paired block
  // still works — it just overrides every key it lists. Polarity follows the
  // skin's authored background when it has one (the skin paints the terminal
  // with it), else the host's.
  const paired = skinIsLight(s.colors ?? {}) ? s.light_colors : s.dark_colors

  const colors = paired && Object.keys(paired).length ? { ...(s.colors ?? {}), ...paired } : (s.colors ?? {})

  return fromSkin(
    colors,
    s.branding ?? {},
    s.banner_logo ?? '',
    s.banner_hero ?? '',
    s.tool_prefix ?? '',
    s.help_header ?? ''
  )
}

// Patch the live theme AND persist it for the next launch's first frame
// (flash-free boot — see lib/themeBoot.ts).
//
// The force-redraw is load-bearing: a theme swap recolors EVERYTHING, but the
// renderer's diff/blit cache treats layout-unchanged regions as reusable, so
// incremental repaints after a swap can tear — stale cells keep the previous
// palette (observed live: gold headers from the boot theme composited with
// slate chrome, dark status fills surviving on a light terminal, half-
// overwritten glyphs reading as "shadows"). One full clear+repaint after the
// new theme has rendered guarantees a coherent frame. Deferred ~2 frames so
// React + Ink flush the recolored tree first; skipping identical themes keeps
// the no-op resolution path (boot cache confirmed by detection) paint-free.
let lastCommittedTheme: Theme | null = null

const commitTheme = (theme: Theme) => {
  // First commit compares against the SEED uiStore mounted with (boot cache
  // or default), not null — otherwise a first resolve that differs from the
  // boot-cached theme skips the anti-tearing repaint (the exact seed≠skin
  // case: cold start defaults dark, then resolves to a light skin).
  const prev = lastCommittedTheme ?? getUiState().theme
  const changed = !themesEqual(prev, theme)

  lastCommittedTheme = theme
  patchUiState({ theme })
  // Persist the config pin alongside the resolved theme + physical
  // background: a pinned session's resolved polarity intentionally
  // disagrees with the background, and caching one without the other
  // recreates the multi-stage flash on the next launch (light first frame →
  // dark skin resolve against the cached background → light config pin).
  const pin = configPinnedTheme ? process.env.HERMES_TUI_THEME : undefined

  writeBootTheme(theme, process.env.HERMES_TUI_BACKGROUND, pin === 'light' || pin === 'dark' ? pin : undefined)

  if (changed) {
    setTimeout(() => forceRedraw(process.stdout), 40).unref?.()
  }
}

const themesEqual = (a: Theme, b: Theme) => {
  if (a === b) {
    return true
  }

  for (const key of Object.keys(a.color) as (keyof Theme['color'])[]) {
    if (a.color[key] !== b.color[key]) {
      return false
    }
  }

  return (
    a.brand.name === b.brand.name &&
    a.brand.prompt === b.brand.prompt &&
    a.bannerLogo === b.bannerLogo &&
    a.bannerHero === b.bannerHero
  )
}

// A skin that owns the background must own BOTH terminal defaults: OSC-11
// paints every cell's backdrop, and OSC-10 re-bases every default-fg token —
// markdown body, borders, anything rendered without an explicit color — onto
// the theme's text color. Without the pair, a dark skin on a light terminal
// leaves default-fg text at the HOST's near-black: invisible. Opt-in stays
// intact: no `background` ⇒ both defaults restore to the terminal's own.
// The text tone resolves through themeToneHex because a limited-palette
// terminal quantizes it to `ansi256(N)`, which OSC-10 cannot speak.
const paintTerminalDefaults = (theme: Theme) => {
  const background = lastSkin?.colors?.background ?? ''

  setTerminalBackground(background)
  setTerminalForeground(isPaintableHex(background) ? themeToneHex(theme.color.text) : '')
}

const applySkin = (s: GatewaySkin) => {
  lastSkin = s
  const theme = themeForSkin(s)

  commitTheme(theme)
  paintTerminalDefaults(theme)
}

/** Re-derive the theme from current detection signals (env overrides, cached
 *  OSC-11 answer) — used by /theme, config sync, and the OSC listener. */
export function reapplyTheme(): void {
  const theme = lastSkin ? themeForSkin(lastSkin) : defaultThemeForCurrentBackground()

  commitTheme(theme)
  // Polarity flips swap paired palettes, so the default fg must track the
  // re-derived text tone even though the skin's background hasn't moved.
  paintTerminalDefaults(theme)
}

/**
 * Apply the persisted mode pin (`display.tui_theme`). 'light'/'dark' bridge
 * to HERMES_TUI_THEME — the priority-2 signal `detectLightMode` already
 * honors (only an explicit HERMES_TUI_LIGHT env var outranks it); 'auto'
 * clears the pin so the OSC-11 probe + env heuristics decide. The pin exists
 * because the probe cannot always be trusted: xterm.js hosts report #000000
 * regardless of the painted background when the editor theme leaves the
 * terminal background unset.
 */
// True once CONFIG (via light/dark) owns the HERMES_TUI_THEME env pin, so an
// 'auto' hydrate knows not to clobber a user's shell-exported pin. A pin the
// boot cache replayed counts as config-owned — it originated from
// display.tui_theme last session, and treating it as a shell export would
// make a stale cached pin unclearable by 'auto'.
let configPinnedTheme = bootSeededPin

export function applyConfiguredTuiTheme(raw: unknown): void {
  const mode = String(raw ?? '')
    .trim()
    .toLowerCase()

  const current = process.env.HERMES_TUI_THEME ?? ''

  if (mode === 'light' || mode === 'dark') {
    // Record config ownership BEFORE the match short-circuit — otherwise a
    // pin that already matches (e.g. env and config agree at boot) leaves
    // configPinnedTheme false, and a later 'auto' would refuse to clear it.
    configPinnedTheme = true

    if (current === mode) {
      return
    }

    process.env.HERMES_TUI_THEME = mode
  } else {
    // 'auto' clears only a pin CONFIG set — never a HERMES_TUI_THEME the user
    // exported in their shell, which is an explicit override that outranks
    // auto-detection (see detectLightMode's priority order).
    if (!current || !configPinnedTheme) {
      return
    }

    configPinnedTheme = false
    delete process.env.HERMES_TUI_THEME
  }

  reapplyTheme()
}

let themeBackgroundSyncStarted = false

/**
 * Re-derive the theme from the terminal's ACTUAL background color once the
 * OSC-11 probe answers. The env heuristics `detectLightMode` runs at module
 * load are blind in xterm.js hosts (VS Code / Cursor set no COLORFGBG), so a
 * light editor terminal otherwise gets the dark fallback palette. The answer
 * is cached into HERMES_TUI_BACKGROUND — the slot `detectLightMode` already
 * reads (and child processes inherit) — then the current skin (or the
 * skinless default) is re-applied against the corrected base. Explicit
 * HERMES_TUI_LIGHT / HERMES_TUI_THEME overrides still win inside
 * detectLightMode, so users can pin a mode regardless of the probe.
 */
/** Infer the terminal's polarity from its reported FOREGROUND (OSC 10).
 *  Transparent profiles lie about the background (unset default = pure
 *  black) but report the theme's real foreground — a bright foreground
 *  means a dark theme and vice versa. Returns a representative background
 *  for the inferred pole, or undefined when the answer is unusable
 *  (mid-gray foregrounds are ambiguous; #000000/#ffffff can be unset
 *  defaults themselves, so only clearly-toned answers count). */
export function polarityBackgroundFromForeground(hex: string): string | undefined {
  const luminance = relativeLuminance(hex)

  if (luminance === null || hex === '#000000' || hex === '#ffffff') {
    return undefined
  }

  if (luminance >= 0.45) {
    return '#1e1e1e'
  }

  if (luminance <= 0.2) {
    return '#ffffff'
  }

  return undefined
}

export function syncThemeToTerminalBackground(): void {
  if (themeBackgroundSyncStarted) {
    return
  }

  themeBackgroundSyncStarted = true

  let resolved = false

  const adopt = (hostBackground: string) => {
    resolved = true
    process.env.HERMES_TUI_BACKGROUND = hostBackground
    reapplyTheme()
  }

  onTerminalBackground(hex => {
    // Exactly-#000000 is the "unset default" fingerprint, not a measurement:
    // xterm.js reports it when the editor theme sets no terminal background
    // (observed: pure black reported on a white Cursor terminal), and tmux
    // answers OSC 11 with its own black fallback regardless of the outer
    // terminal — and tmux also strips TERM_PROGRAM, so no host allow-list
    // can catch it. Real dark themes report their actual surface (#1e1e1e,
    // #282828, …). Distrusting pure black universally is safe: the OSC-10
    // foreground below resolves the pole for transparent hosts, and a truly
    // pure-black terminal lands on dark either way.
    if (hex === '#000000') {
      // The CURRENT terminal answered with an untrusted value — a background
      // the boot cache seeded is from another era and must not keep
      // outranking the live fallback chain (previous light session + new
      // pure-black terminal stayed light forever: OSC-10 pure-white is also
      // rejected, and the macOS fallback refuses to run while the slot is
      // occupied). Clear the stale hint, give OSC-10 (same startup batch)
      // first claim, then settle via env heuristics if nothing answered.
      if (invalidateBootBackground()) {
        setTimeout(() => {
          if (!resolved) {
            reapplyTheme()
          }
        }, 250).unref?.()
      }

      return
    }

    adopt(hex)
  })

  // Mid-session theme switch (focus regain or a DEC 2031 notice re-probed OSC 11). Pins still outrank it
  // in detectLightMode. An answer equal to the active skin's own OSC 11 paint says nothing about the host.
  onTerminalBackgroundChange(hex => {
    if (hex !== '#000000' && hex !== lastSkin?.colors?.background?.toLowerCase()) {
      adopt(hex)
    }
  })

  // Foreground tiebreaker for the distrusted-background case. The two OSC
  // replies arrive in the same startup batch; this listener only commits when
  // the background didn't (first-writer-wins via `resolved`), and an explicit
  // user pin still outranks it inside detectLightMode.
  onTerminalForeground(hex => {
    if (resolved || process.env.HERMES_TUI_THEME || process.env.HERMES_TUI_LIGHT) {
      return
    }

    const inferred = polarityBackgroundFromForeground(hex)

    if (inferred) {
      adopt(inferred)
    }
  })

  // Last-resort inference when the probe never answers (or answered with the
  // untrusted default): on macOS, editor themes overwhelmingly track the
  // system appearance, so `AppleInterfaceStyle` is a strong prior. Runs only
  // when no explicit signal exists (env pins/COLORFGBG all beat the cache
  // slot this writes), after giving the probe a beat to answer.
  setTimeout(() => {
    if (
      resolved ||
      process.platform !== 'darwin' ||
      process.env.HERMES_TUI_BACKGROUND ||
      process.env.HERMES_TUI_THEME ||
      process.env.HERMES_TUI_LIGHT ||
      process.env.COLORFGBG
    ) {
      return
    }

    execFile('defaults', ['read', '-g', 'AppleInterfaceStyle'], (error, stdout) => {
      if (resolved || process.env.HERMES_TUI_BACKGROUND || process.env.HERMES_TUI_THEME) {
        return
      }

      // `defaults read` exits non-zero when the key is absent — which MEANS
      // light mode; "Dark" means dark. Cache as an inferred background so
      // every later signal (config pin, real OSC answer) still outranks it.
      const dark = !error && stdout.trim() === 'Dark'

      // Mark resolved so a LATE OSC-10 foreground reply (also an inference)
      // can't re-flip this committed guess after the fact — visible churn.
      // A real OSC-11 background answer still corrects it: that listener
      // intentionally doesn't gate on `resolved` (a measurement outranks an
      // inference).
      adopt(dark ? '#1e1e1e' : '#ffffff')
    })
  }, 1500).unref?.()
}

const dropBgTask = (taskId: string) =>
  patchUiState(state => {
    const next = new Set(state.bgTasks)
    next.delete(taskId)

    return { ...state, bgTasks: next }
  })

const pushUnique =
  (max: number) =>
  <T>(xs: T[], x: T): T[] =>
    xs.at(-1) === x ? xs : [...xs, x].slice(-max)

const pushThinking = pushUnique(6)
const pushNote = pushUnique(6)
const pushTool = pushUnique(8)

const KNOWN_SUBAGENT_STATUSES = new Set<SubagentStatus>([
  'completed',
  'error',
  'failed',
  'interrupted',
  'queued',
  'running',
  'timeout'
])

const normalizeSubagentStatus = (status: unknown, fallback: SubagentStatus): SubagentStatus => {
  if (typeof status !== 'string') {
    return fallback
  }

  const normalized = status.toLowerCase() as SubagentStatus

  return KNOWN_SUBAGENT_STATUSES.has(normalized) ? normalized : fallback
}

interface VoiceTranscriptDeps {
  enqueue: GatewayEventHandlerContext['composer']['enqueue']
  getFullConfigOnce: () => Promise<ConfigFullResponse | null>
  setInput: GatewayEventHandlerContext['composer']['setInput']
  setVoiceEnabled: GatewayEventHandlerContext['voice']['setVoiceEnabled']
  setVoiceProcessing: GatewayEventHandlerContext['voice']['setProcessing']
  setVoiceRecording: GatewayEventHandlerContext['voice']['setRecording']
  submitRef: GatewayEventHandlerContext['submission']['submitRef']
  sys: GatewayEventHandlerContext['system']['sys']
}

function handleVoiceTranscript(
  payload: Extract<AnyGatewayEvent, { type: 'voice.transcript' }>['payload'],
  deps: VoiceTranscriptDeps
): void {
  const {
    enqueue,
    getFullConfigOnce,
    setInput,
    setVoiceEnabled,
    setVoiceProcessing,
    setVoiceRecording,
    submitRef,
    sys
  } = deps

  // Explicit user-intent stop: the user said (or typed) a bare stop
  // phrase. The backend already halted the capture loop and flipped
  // voice mode off — mirror it here like a manual /voice off, and say
  // so (this is intent, not the no-speech timeout below).
  if (payload?.stop_phrase) {
    setVoiceEnabled(false)
    setVoiceRecording(false)
    setVoiceProcessing(false)
    sys(t('gatewayMsg.voice.stopPhrase'))

    return
  }

  // CLI parity: the 3-strikes silence detector flipped off automatically.
  // Mirror that on the UI side and tell the user why the mode is off.
  if (payload?.no_speech_limit) {
    setVoiceEnabled(false)
    setVoiceRecording(false)
    setVoiceProcessing(false)
    sys(t('gatewayMsg.voice.noSpeechLimit'))

    return
  }

  const text = String(payload?.text ?? '').trim()

  if (!text) {
    return
  }

  const destination = captureDestination()
  void getFullConfigOnce().then(cfg => {
    if (!isCurrentDestination(destination)) {
      enqueue?.(text, text, destination)

      return
    }

    const submitMode = normalizeVoiceSubmitMode(cfg?.config?.voice?.submit_mode)

    if (submitMode === 'draft') {
      setInput(current => (current.trim() ? `${current.trimEnd()} ${text}` : text))

      return
    }

    // Default to CLI parity. Clear + defer submit so the cleared input
    // is committed before submit reads it; invalid config also falls
    // back to this established direct-submit behavior.
    setInput('')
    setTimeout(() => {
      if (isCurrentDestination(destination)) {
        // Only a transcript submitted where it was spoken is a voice turn;
        // one re-routed to its own session's queue lands as typed text.
        markNextSubmitVoice(text)
        submitRef.current(text)
      } else {
        enqueue?.(text, text, destination)
      }
    }, 0)
  })
}

// What the ended turn's job card saved, one transcript line each, below the reply.
function writeHeldOutcomes(sys: (text: string) => void) {
  for (const line of turnController.takeHeldOutcomes()) {
    sys(line)
  }
}

interface ErrorEventSinks {
  panel: GatewayEventHandlerContext['transcript']['panel']
  setStatus: (status: string) => void
  sys: GatewayEventHandlerContext['system']['sys']
}

function handleErrorEvent(
  payload: Extract<AnyGatewayEvent, { type: 'error' }>['payload'],
  versionedGenericError: boolean,
  { panel, setStatus, sys }: ErrorEventSinks
): void {
  // Build/RPC failures are not authority to settle a versioned turn.
  if (versionedGenericError) {
    sys(`error: ${String(payload?.message || t('gatewayMsg.error.unknown'))}`)

    return
  }

  const message = String(payload?.message || t('gatewayMsg.error.unknown'))

  turnController.recordError(message)
  writeHeldOutcomes(sys)
  flashPet('failed')

  turnController.pushActivity(message, 'error')

  if (NO_PROVIDER_RE.test(message)) {
    panel(setupRequiredTitle(), buildSetupRequiredSections())
    setStatus(t('session.status.setupRequired'))

    return
  }

  sys(`error: ${describeRpcError(new Error(message))}`)
  setStatus('ready')
}

/** Live usage tick while a turn runs (see tui_gateway _start_usage_ticker): keeps the status-bar
 *  context window current mid-turn instead of only at message.complete. The session filter at the
 *  top of the handler already dropped ticks for non-focused sessions. */
function applyUsageTick(payload: Extract<AnyGatewayEvent, { type: 'session.usage' }>['payload']): void {
  const usage = usageFromTick(payload) // canonical: the owner's counters at the top level

  if (usage) {
    patchUiState(state => ({ ...state, usage: mergeUsageStable(state.usage, usage as Partial<Usage>) }))
  }
}

function reportDeferredEffort(update: Record<string, unknown> | undefined, sys: (text: string) => void) {
  if (update?.operation === 'reasoning' && update.status === 'refused') {
    sys(`error: ${String(update.detail ?? update.reason ?? 'refused')}`)
  }
}

/** A model pick made during a turn resolves at the next turn boundary. The owner announces a pick
 *  that did not apply on `session.updated`: a refusal is named and the committed model shown again;
 *  a guarded target asks with the same dialog as `/model`. Applied picks arrive as session.info. */
function applyDeferredPickOutcome(
  update: Record<string, unknown> | undefined,
  sid: null | string | undefined,
  gw: { request: (method: string, params?: Record<string, unknown>) => Promise<unknown> },
  sys: (text: string) => void
): void {
  if (update?.operation !== 'model' || !sid) {
    reportDeferredEffort(update, sys)

    return
  }

  if (update.status === 'refused') {
    const info = getUiState().info

    if (info && typeof update.model === 'string' && update.model) {
      patchUiState({ info: { ...info, model: update.model, ...(typeof update.provider === 'string' ? { provider: update.provider } : {}) } })
    }

    sys(t('slashCmd.session.model.deferredRefused', String(update.target_model ?? ''), String(update.reason ?? 'refused')))

    return
  }

  if (update.status === 'confirmation_required' && typeof update.confirm === 'string') {
    const pick = (update.payload ?? {}) as { model?: string; provider?: string; reasoning?: string }
    // The confirmed resend is the same selection: its level commits with the model.
    const arg = `${pick.model ?? ''}${pick.provider ? ` --provider ${pick.provider}` : ''}${pick.reasoning ? ` --reasoning ${pick.reasoning}` : ''}`

    openModelConfirmation(update.confirm_message as string | undefined, String(update.target_model ?? pick.model ?? ''), () =>
      void mutateCanonicalSession(gw, sid, 'model', arg, undefined, update.confirm as string).then(
        mutation => {
          // Refused again (a queued turn or another pick moved the session first): say so once,
          // never re-ask in a loop.
          if (mutation?.result.status === 'confirmation_required') {
            sys(t('slashCmd.session.model.confirmStale'))
          }
        },
        (error: unknown) => sys(`error: ${rpcErrorMessage(error)}`)
      )
    )
  }
}

interface SessionInfoSinks {
  appendMessage: (msg: Msg) => void
  setHistoryItems: GatewayEventHandlerContext['transcript']['setHistoryItems']
  setStatus: (status: string) => void
}

function applySessionInfo(payload: unknown, { appendMessage, setHistoryItems, setStatus }: SessionInfoSinks): void {
  const current = getUiState().info
  const incoming = payload as SessionInfo | undefined

  if (!incoming) {
    return
  }

  if (incoming.profile_name && current?.profile_name && incoming.profile_name !== current.profile_name) {
    return
  }

  let info: SessionInfo = { ...current, ...incoming }

  // A busy-time admission painted no bubble at submit; paint it when the
  // authority starts it, so it lands after the previous assistant reply.
  for (const started of newlyStartedRows(current?.pending_submissions, incoming.pending_submissions)) {
    markBubbleShown(started.input_id)
    // Submitted here: show it as it was typed, chips and their sections.
    const pastes = started.user ? takePastes(started.user) : undefined
    appendMessage({ role: 'user', text: pastes?.display ?? started.user, ...(pastes && { pastes: pastes.pastes }) })
  }

  // A replayed snapshot can be the only terminal signal after reconnect.
  // Missing running on older gateways must not clear a live turn.
  if (incoming.running === true) {
    patchUiState({ busy: true, status: 'running…' })
  }

  if (incoming.running === false) {
    turnController.clearStatusTimer()
    // The authority settles the row before it publishes the final, so this snapshot
    // can land a frame ahead of `message.complete`; the trail (tool rows, reasoning)
    // stays parked for that final to archive instead of being dropped here.
    turnController.idle({ keepTurnArchive: true })
    setStatus('ready')
  }

  // Agent-less producers (lazy cwd switches, `_fallback_session_info`) send
  // payloads without a durable id — keep the one we already track so a
  // later reconnect still resumes this session.
  const storedSid = info.stored_session_id || getUiState().storedSid

  if (storedSid) {
    info = { ...info, stored_session_id: storedSid }
  }

  patchUiState(state => ({
    ...state,
    info,
    status: state.status === t('session.status.startingAgent') ? 'ready' : state.status,
    storedSid,
    // Only a frame that carries usage applies it: `info` also holds the previous snapshot's (stale) one.
    usage: incoming.usage ? mergeUsageStable(state.usage, incoming.usage) : state.usage
  }))

  setHistoryItems(prev => prev.map(m => (m.kind === 'intro' ? { ...m, info } : m)))
}

/** Billing wall (out of credits / payment required) or a window plan's limit (`error_surface.usage_limit`). */
function confirmBillingWall(
  payload: Extract<AnyGatewayEvent, { type: 'message.complete' }>['payload'],
  ctx: GatewayEventHandlerContext
): void {
  const { submitRef } = ctx.submission

  const surface = payload?.error_surface as { code?: string; usage_limit?: UsageLimit | null } | null | undefined

  const usageLimit = surface?.usage_limit

  if (usageLimit) {
    return confirmUsageLimit(usageLimit, ctx)
  }

  // A window plan's limit is not an empty wallet: its sentence is in the transcript already.
  if (!payload?.billing || surface?.code === 'usage_window') {
    return
  }

  const block = payload.billing
  const copy = billingDialogCopy(block)

  patchOverlayState({
    confirm: {
      cancelLabel: copy.cancelLabel,
      confirmLabel: copy.confirmLabel,
      detail: copy.detail,
      onConfirm: () => {
        if (block.is_nous) {
          submitRef.current('/billing topup')
        } else if (block.billing_url) {
          openExternalUrl(block.billing_url)
        } else {
          submitRef.current('/model')
        }
      },
      title: copy.title
    }
  })
}

/** A window plan's limit: one ask, switch to the plan's recommended model (this session) and re-send,
 *  or dismiss. The sentence is already in the transcript. */
function confirmUsageLimit(usageLimit: UsageLimit, ctx: GatewayEventHandlerContext): void {
  const { gw, rpc } = ctx.gateway
  const { sys } = ctx.system
  const { submitRef } = ctx.submission
  const dialog = usageLimitDialog(usageLimit)

  patchOverlayState({
    confirm: {
      cancelLabel: dialog.cancelLabel,
      confirmLabel: dialog.confirmLabel,
      detail: dialog.detail,
      onConfirm: () => {
        if (!dialog.switchValue) {
          submitRef.current('/billing topup')

          return
        }

        const sid = getUiState().sid

        // The owner refuses `config.set model`: a pick is the session-scoped `session.mutate`.
        if (gw.isCanonical && sid) {
          void switchCanonicalModel(gw, sid, dialog.switchValue, sys, () => submitRef.current('/retry')).catch(
            (e: unknown) => sys(`error: ${rpcErrorMessage(e)}`)
          )

          return
        }

        // Switch first; re-send only once it landed (or was queued for the next turn).
        void rpc<{ deferred?: boolean; value?: string }>('config.set', {
          key: 'model',
          session_id: sid,
          value: dialog.switchValue
        })
          .then(r => {
            // `/retry` targets the active chat: never rewind one the user opened meanwhile.
            if (getUiState().sid !== sid) {
              return
            }

            if (!r?.value) {
              return sys('error: model switch failed')
            }

            sys(`model → ${r.value}`)
            patchUiState(state => ({
              ...state,
              info: state.info ? { ...state.info, model: r.value! } : state.info
            }))
            submitRef.current('/retry')
          })
          .catch((e: unknown) => sys(`error: ${rpcErrorMessage(e)}`))
      },
      title: dialog.title
    }
  })
}

export function createGatewayEventHandler(ctx: GatewayEventHandlerContext): (ev: AnyGatewayEvent) => void {
  syncThemeToTerminalBackground()

  const { gw, rpc } = ctx.gateway
  const { STARTUP_RESUME_ID, newSession, recoverSidRef, resumeById, setCatalog } = ctx.session
  const { bellOnComplete, bellOnPrompt, stdout, sys } = ctx.system

  // display.bell_on_prompt — BEL whenever a blocking prompt modal opens
  // (same mechanism as bell_on_complete; works over SSH, triggers tmux bell-action).
  const ringCompleteBell = () => {
    if (bellOnComplete && stdout?.isTTY) {
      stdout.write('\x07')
    }
  }

  const onVoiceError = (e: unknown) => sys(t('session.input.voiceError', rpcErrorMessage(e)))

  const ringPromptBell = () => {
    if (bellOnPrompt && stdout?.isTTY) {
      stdout.write('\x07')
    }
  }

  const { appendMessage, panel, setHistoryItems } = ctx.transcript
  const { setInput, enqueue } = ctx.composer
  const { submitLiteralRef, submitRef } = ctx.submission
  const { setProcessing: setVoiceProcessing, setRecording: setVoiceRecording, setVoiceEnabled } = ctx.voice

  let pendingThinkingStatus = ''
  let thinkingStatusTimer: null | ReturnType<typeof setTimeout> = null
  let startupPromptSubmitted = false

  // Request IDs of clarify prompts we've already flushed to the transcript as
  // an abandoned-prompt record, so the tool.complete and message.complete
  // paths can't both persist the same prompt twice.
  const persistedAbandonedClarify = new Set<string>()
  const showChallenge = createFreeTierChallengePresenter(sys, openExternalUrl)
  const showBillingVerification = createBillingVerificationPresenter(sys, openExternalUrl)

  // When a clarify prompt is dismissed without an answer (the backend request
  // timed out and returned no answer), the live ClarifyPrompt overlay is
  // left set until the next turn's idle() silently nulls it — so the question
  // and options vanish from the screen while the agent's follow-up still refers
  // to them.  The reliable signal is the clarify tool's own tool.complete (and,
  // as a backstop, message.complete): at those points the overlay is provably
  // still set on a timeout, but already cleared by answerClarifyQuestion() on a
  // real answer (so this no-ops there).  Flush the question into the
  // transcript as a persistent system line, then clear the overlay.
  const flushAbandonedClarify = () => {
    const { clarify } = getOverlayState()

    if (!clarify || persistedAbandonedClarify.has(clarify.requestId)) {
      return
    }

    persistedAbandonedClarify.add(clarify.requestId)
    appendMessage({
      role: 'system',
      text: formatAbandonedClarify(clarify.questions, clarify.answers ?? {}, t('gatewayMsg.clarify.timedOut'))
    })
    patchOverlayState({ clarify: null })
  }

  // Inject the disk-save callback into turnController so recordMessageComplete
  // can fire-and-forget a persist without having to plumb a gateway ref around.
  turnController.persistSpawnTree = async (subagents, sessionId) => {
    try {
      const startedAt = subagents.reduce<number>((min, s) => {
        if (!s.startedAt) {
          return min
        }

        return min === 0 ? s.startedAt : Math.min(min, s.startedAt)
      }, 0)

      const top = topLevelSubagents(subagents)
        .map(s => s.goal)
        .filter(Boolean)
        .slice(0, 2)

      const label = top.length ? top.join(' · ') : `${subagents.length} subagents`

      await rpc('spawn_tree.save', {
        finished_at: Date.now() / 1000,
        label: label.slice(0, 120),
        session_id: sessionId ?? 'default',
        started_at: startedAt ? startedAt / 1000 : null,
        subagents
      })
    } catch {
      // Persistence is best-effort; in-memory history is the authoritative
      // same-session source.  A write failure doesn't block the turn.
    }
  }

  // Refresh delegation caps at most every 5s so the status bar HUD can
  // render a /warning close to the configured cap without spamming the RPC.
  let lastDelegationFetchAt = 0

  // ── Shared full-config read ──────────────────────────────────────────
  //
  // Several concerns need `display.*` flags at startup (the /agents nudge
  // gate below, the auto-resume check in the `gateway.ready` handler).
  // Memoize the `config.get full` RPC so we make exactly one round-trip
  // instead of one per concern.  Resolves to null on RPC failure; callers
  // treat null as "use defaults".
  let fullConfigPromise: null | Promise<ConfigFullResponse | null> = null

  const getFullConfigOnce = (): Promise<ConfigFullResponse | null> => {
    fullConfigPromise ??= rpc<ConfigFullResponse>('config.get', { key: 'full' }).catch(() => null)

    return fullConfigPromise
  }

  // ── Nudge toward /agents on delegation ───────────────────────────────
  //
  // When `display.tui_agents_nudge` is enabled (default true), the first
  // time a turn starts delegating we drop a single transient activity hint
  // ("subagents working · /agents to watch live") so the user discovers the
  // spawn-tree dashboard instead of staring at a quiet transcript — without
  // hijacking the screen by force-opening an overlay.  Guards:
  //   • fires at most once per turn (`agentsNudgedThisTurn`)
  //   • silent if the overlay is already open (nothing to advertise)
  // Reset on `message.start`.  The config flag is fetched once, lazily;
  // until it resolves we assume the default (on).
  let agentsNudgeEnabled = true
  let agentsNudgeConfigFetched = false
  let agentsNudgedThisTurn = false

  const ensureAgentsNudgeConfig = () => {
    if (agentsNudgeConfigFetched) {
      return
    }

    agentsNudgeConfigFetched = true
    getFullConfigOnce().then(cfg => {
      // Only an explicit `false` disables it; absent/unknown keeps default on.
      if (cfg?.config?.display?.tui_agents_nudge === false) {
        agentsNudgeEnabled = false
      }
    })
  }

  const maybeNudgeAgents = () => {
    ensureAgentsNudgeConfig()

    if (!agentsNudgeEnabled || agentsNudgedThisTurn) {
      return
    }

    // Already watching → no point advertising the dashboard.  Don't burn the
    // turn's nudge credit here: if the user closes the overlay later in the
    // same turn while delegation is still ongoing, a subsequent event should
    // still be allowed to nudge.  The flag is only set once we actually push.
    if (getOverlayState().agents) {
      return
    }

    agentsNudgedThisTurn = true
    turnController.pushActivity(t('gatewayMsg.agents.workingNudge'), 'info')
  }

  const resetAgentsNudgeTurnState = () => {
    agentsNudgedThisTurn = false
  }

  const refreshDelegationStatus = (force = false) => {
    const now = Date.now()

    if (!force && now - lastDelegationFetchAt < 5000) {
      return
    }

    lastDelegationFetchAt = now
    rpc<DelegationStatusResponse>('delegation.status', {})
      .then(r => applyDelegationStatus(r))
      .catch(() => {})
  }

  const setStatus = (status: string) => {
    pendingThinkingStatus = ''

    if (thinkingStatusTimer) {
      clearTimeout(thinkingStatusTimer)
      thinkingStatusTimer = null
    }

    patchUiState({ status })
  }

  const scheduleThinkingStatus = (status: string) => {
    pendingThinkingStatus = status

    if (thinkingStatusTimer) {
      return
    }

    thinkingStatusTimer = setTimeout(() => {
      thinkingStatusTimer = null
      patchUiState({ status: pendingThinkingStatus || statusFromBusy() })
    }, STREAM_BATCH_MS)
  }

  const restoreStatusAfter = (ms: number) => {
    turnController.clearStatusTimer()
    turnController.statusTimer = setTimeout(() => {
      turnController.statusTimer = null
      patchUiState({ status: statusFromBusy() })
    }, ms)
  }

  const scheduleStartupPrompt = () => {
    if (startupPromptSubmitted || (!STARTUP_QUERY && !STARTUP_IMAGE)) {
      return
    }

    startupPromptSubmitted = true
    setTimeout(async () => {
      let sid = getUiState().sid

      for (let i = 0; !sid && i < 40; i += 1) {
        await new Promise(resolve => setTimeout(resolve, 100))
        sid = getUiState().sid
      }

      if (!sid) {
        return sys(t('gatewayMsg.startup.querySkipped'))
      }

      const destination = captureDestination()
      const attachments: ImageAttachment[] = []

      if (STARTUP_IMAGE) {
        try {
          if (gw.isCanonical) {
            const image = await stageImagePath(STARTUP_IMAGE, gw, destination)
            attachments.push({ path: image.path, mime: image.mime })
          } else {
            await rpc('image.attach', { path: STARTUP_IMAGE, session_id: sid })
          }
        } catch (e) {
          return sys(t('gatewayMsg.startup.imageAttachFailed', rpcErrorMessage(e)))
        }
      }

      // Startup queries are arbitrary launcher/script text (Omarchy prompted
      // launches, `hermes --tui -q "…"`) — submit LITERALLY, bypassing the
      // slash/!/interpolation dispatcher, matching one-shot's semantics.
      if (!isCurrentDestination(destination)) {
        return sys(t('canonical.submit.startupQuerySwitched'))
      }

      submitLiteralRef.current(STARTUP_QUERY || 'What do you see in this image?', attachments)
    }, 0)
  }

  // Terminal statuses are never overwritten by late-arriving live events —
  // otherwise a stale `subagent.start` / `spawn_requested` can clobber a
  // terminal state from complete (failed/interrupted/timeout/error).
  const isTerminalStatus = (s: SubagentProgress['status']) =>
    s === 'completed' || s === 'error' || s === 'failed' || s === 'interrupted' || s === 'timeout'

  const keepTerminalElseRunning = (s: SubagentProgress['status']) => (isTerminalStatus(s) ? s : 'running')

  const handleReady = (skin?: GatewaySkin) => {
    if (skin) {
      applySkin(skin)
    }

    // Requesting the snapshot also subscribes this gateway to future transitions.
    const authBaseline = providerAuthHealth.snapshotBaseline()
    void rpc<{ providers: unknown[] }>('provider.auth.status', {})
      .then(snapshot => {
        if (Array.isArray(snapshot?.providers)) {
          providerAuthHealth.hydrate(snapshot.providers, authBaseline)
        }
      })
      .catch(() => undefined) // Older gateways have no health endpoint.

    reportStartupLatency(gw)

    // Kick off the config fetch once the gateway is actually ready. If handler
    // construction does this during React render, a startup transport error can
    // report through sys(), mutate transcript state, and trip React's
    // "too many re-renders" guard in embedded dashboard PTYs.
    ensureAgentsNudgeConfig()

    // Arm "Hey Hermes" if this surface owns it (server gates on config).
    // Fire-and-forget + idempotent server-side, so reconnects are harmless.
    // Skipped when the user explicitly ran `/wake off` this session — an
    // explicit opt-out must survive gateway reconnects (see wakeState.ts).
    if (!isWakeUserDisabled()) {
      void rpc('wake.start', { surface: 'tui' }).catch(() => undefined)
    }

    // The pre-session catalog; useSlashCatalog owns every session-bound load, reconnects included.
    if (!getUiState().sid) {
      void loadSlashCatalog(rpc, null, setCatalog)
    }

    // Keep the recovery target until resume succeeds, including across a second
    // disconnect during setup or history loading. Recovery never resends the prompt.
    const recoverSid = recoverSidRef?.current

    if (recoverSidRef && recoverSid) {
      void resumeById(recoverSid).then(() => {
        if (getUiState().sid && recoverSidRef.current === recoverSid) {
          recoverSidRef.current = null
        }
      })
      // After resumeById: it synchronously sets status to 'resuming…' on entry,
      // so override it here to keep the distinct "recovering" label visible for
      // the duration of the resume RPC (which later flips status to 'ready').
      patchUiState({ status: t('gatewayMsg.status.recoveringSession') })

      return
    }

    if (STARTUP_RESUME_ID) {
      patchUiState({ status: t('session.status.resuming') })
      // An explicit --resume is a contract: if the gateway refuses it, the TUI
      // must not silently continue into a fresh chat (#143907). Wait for the
      // outcome instead of fire-and-forget: on refusal, keep the failure in
      // the transcript (panel, not a one-line flash), hold a failure status,
      // and do NOT schedule the startup prompt — a new session now requires
      // an explicit /new. A superseded flight (undefined) keeps the previous
      // behaviour: the newer attach owns the outcome.
      void Promise.resolve(resumeById(STARTUP_RESUME_ID)).then(
        resumed => {
          if (resumed) {
            scheduleStartupPrompt()

            return
          }

          if (resumed === null) {
            panel(t('gatewayMsg.startup.resumeFailedTitle', STARTUP_RESUME_ID), [
              { text: t('gatewayMsg.startup.resumeFailedBody') },
              {
                rows: [['/new', t('gatewayMsg.startup.resumeFailedNewRow')]],
                title: t('gatewayMsg.startup.resumeFailedActionsTitle')
              }
            ])
            patchUiState({ status: t('session.status.resumeFailed') })
          }
        },
        () => undefined
      )

      return
    }

    // Opt-in: when `display.tui_auto_resume_recent` is true, look up
    // the most recent human-facing session and resume it instead of
    // forging a brand-new one.  Mirrors classic CLI's `hermes -c` /
    // `hermes --tui` muscle memory and addresses the audit's "session
    // unrecoverable after disconnection" gap.  Default off so existing
    // users aren't surprised.  (Shares the memoized full-config read.)
    getFullConfigOnce()
      .then(cfg => {
        if (!cfg?.config?.display?.tui_auto_resume_recent) {
          patchUiState({ status: t('gatewayMsg.status.forgingSession') })
          void newSession()
          scheduleStartupPrompt()

          return
        }

        return rpc<SessionMostRecentResponse>('session.most_recent', {}).then(r => {
          const target = r?.session_id

          if (target) {
            patchUiState({ status: t('gatewayMsg.status.resumingMostRecent') })
            resumeById(target)
            scheduleStartupPrompt()

            return
          }

          patchUiState({ status: t('gatewayMsg.status.forgingSession') })
          void newSession()
          scheduleStartupPrompt()
        })
      })
      .catch(() => {
        patchUiState({ status: t('gatewayMsg.status.forgingSession') })
        void newSession()
        scheduleStartupPrompt()
      })
  }

  type NoticeEventPayload = Extract<AnyGatewayEvent, { type: 'notification.show' }>['payload']

  const showGatewayNotice = (p: NoticeEventPayload) => {
    if (!p?.text) {
      return
    }

    // A notice with a full question (the low-disk auto-prune prompt) prints it into the
    // transcript once: the status slot is one truncated line and would drop the commands.
    if (typeof p.detail === 'string' && p.detail.trim()) {
      sys(p.detail)
    }

    turnController.showNotice({
      id: p.id ?? undefined,
      key: p.key ?? undefined,
      kind: p.kind === 'ttl' ? 'ttl' : 'sticky',
      level: isNoticeLevel(p.level) ? p.level : 'info',
      text: p.text,
      ttl_ms: p.ttl_ms ?? null
    })
  }

  const handleStatusUpdate = (p: Extract<AnyGatewayEvent, { type: 'status.update' }>['payload']) => {
    if (!p?.text) {
      return
    }

    // The transcript keeps what a job card saved; the status bar and activity list would repeat it.
    if (p.kind === 'schedule_outcome') {
      if (!turnController.holdOutcome(p.text)) {
        sys(p.text)
      }

      return
    }

    if (p.kind === 'goal') {
      sys(p.text)

      const brief = p.text.startsWith('✓')
        ? t('gatewayMsg.goal.complete')
        : p.text.startsWith('↻')
          ? t('gatewayMsg.goal.continuing')
          : p.text.startsWith('⏸')
            ? t('gatewayMsg.goal.paused')
            : 'ready'

      setStatus(brief)
      restoreStatusAfter(6000)

      return
    }

    setStatus(p.text)

    if (p.kind === 'compressing' || p.kind === 'compacting') {
      sys(p.text)
      turnController.clearStatusTimer()
      patchUiState({ compacting: true })

      return
    }

    if (p.kind === 'compacted') {
      patchUiState({ compacting: false })
    }

    if (!p.kind || p.kind === 'status') {
      return
    }

    if (turnController.lastStatusNote !== p.text) {
      turnController.lastStatusNote = p.text
      turnController.pushActivity(
        p.text,
        p.kind === 'error' ? 'error' : p.kind === 'warn' || p.kind === 'approval' ? 'warn' : 'info'
      )
    }

    restoreStatusAfter(4000)
  }

  const providerAuthHealth = createProviderAuthHealthHandler({
    clearNotice: key => turnController.clearNotice(key),
    showNotice: payload => showGatewayNotice(payload)
  })

  // Shared-control settles and the skills.changed catalog refetch need no per-event state. The
  // next-prompt suggestion track only watches the frames, so nothing here stops on it.
  const handledBeforeSwitch = (ev: AnyGatewayEvent, sid: null | string) => {
    notePromptSuggestionFrame(ev, sid)
    if (ev.type === 'provider.auth.changed') {
      providerAuthHealth.handleEvent(ev.payload)

      return true
    }

    return settleSharedPrompt(ev) || refreshSlashCatalogOnSkillsChange(ev, rpc, setCatalog)
  }

  return (ev: AnyGatewayEvent) => {
    const sid = getUiState().sid

    if (ev.session_id && sid && ev.session_id !== sid && !ev.type.startsWith('gateway.')) {
      return
    }

    const current = getUiState().info
    const genericError = isGenericErrorEvent(ev)

    if (fenceLifecycleEvent(ev, current, genericError)) {
      return
    }

    if (handledBeforeSwitch(ev, sid)) {
      return
    }

    if (handleVoiceCapture(ev, ctx.voice)) {
      return
    }

    if (SYSTEM_LINE_EVENTS.has(ev.type)) {
      const text = String((ev.payload as { text?: unknown } | undefined)?.text ?? '').trim()

      if (text) {
        sys(text)
      }

      return
    }

    switch (ev.type) {
      case 'connection.request':
        if (ev.payload) {
          applyConnectionRequest(ev.payload)
        }

        return

      case 'connection.update':
        if (ev.payload) {
          // The settling frame is the only record of how each app ended; the card is gone by then.
          for (const line of applyConnectionUpdate(ev.payload)) {
            sys(line)
          }
        }

        return

      case 'gateway.ready':
        handleReady(ev.payload?.skin)

        return

      case 'skin.changed':
        if (ev.payload) {
          applySkin(ev.payload)
        }

        return

      case 'free_tier.challenge':
        showChallenge(ev.payload)

        return

      case 'session.info':
        applySessionInfo(ev.payload, { appendMessage, setHistoryItems, setStatus })

        return

      case 'session.updated' as typeof ev.type:
        applyDeferredPickOutcome(ev.payload as Record<string, unknown> | undefined, sid, gw, sys)

        return

      case 'session.replay_gap':
        // The authority retired this subscription (fanout overflow) while the
        // socket stayed healthy, so no reconnect will ever re-attach it and the
        // turn's completion can no longer arrive. Only the focused session
        // reaches here (the sid filter above dropped the rest; activating one
        // of those later gets a fresh subscription anyway). Re-attach through
        // the resume path — same as desktop's replay-gap consumer — for an
        // authoritative snapshot + fresh subscription; the draft and pending
        // inputs stay fenced to their captured destination.
        if (sid) {
          resumeById(sid)
        }

        return

      case 'session.usage':
        applyUsageTick(ev.payload)

        return
      case 'thinking.delta': {
        if (!getUiState().busy) {
          return
        }

        const text = ev.payload?.text

        if (text !== undefined) {
          const value = String(text)
          scheduleThinkingStatus(value || statusFromBusy())

          if (value) {
            turnController.recordReasoningDelta(value)
          }
        }

        return
      }

      case 'session.control.update':
        applyControlSnapshot(sid, ev.payload?.control)

        return

      case 'message.start':
        resetAgentsNudgeTurnState()
        writeHeldOutcomes(sys) // the last turn ended without its message.complete
        turnController.startMessage()

        return
      case 'status.update':
        handleStatusUpdate(ev.payload)

        return

      case 'notification.show': {
        // Credits/usage notice from the gateway. Payload is snake_case on the
        // wire and stays snake_case in UiState.notice (no mapping layer). The
        // text already carries its own glyph; turnController decides whether to
        // show now or hold until turn end (FaceTicker wins while busy).
        showGatewayNotice(ev.payload)

        return
      }

      case 'notification.clear':
        // Key-matched clear only — a stale/late clear must not wipe a newer
        // notice (turnController guards the key match).
        turnController.clearNotice(ev.payload?.key)

        return

      case 'billing.step_up.verification':
        showBillingVerification(ev.payload)

        return
      case 'gateway.stderr': {
        // Every raw line is already in the /logs buffer (gatewayClient.pushLog).
        // Only failure-looking lines earn an activity row, and a traceback's
        // many lines collapse into one (pushActivity dedupes a repeated tail).
        if (!ev.payload) {
          return
        }

        const line = String(ev.payload.line)

        if (stderrLooksLikeProblem(line)) {
          turnController.pushActivity(stderrProblemActivity(line), 'warn')
        }

        return
      }

      case 'gateway.reconnecting': {
        const { attempt, delay_ms: delayMs } = ev.payload ?? {}

        setStatus(backendReconnecting(attempt, delayMs))

        return
      }

      case 'browser.progress': {
        const message = String(ev.payload?.message ?? '').trim()

        if (message) {
          sys(message)
        }

        return
      }

      case 'voice.transcript':
        // Pass the handler-construction captures (same references as before extraction).
        handleVoiceTranscript(ev.payload, {
          enqueue,
          getFullConfigOnce,
          setInput,
          setVoiceEnabled,
          setVoiceProcessing,
          setVoiceRecording,
          submitRef,
          sys
        })

        return
      case 'wake.detected': {
        // "Hey Hermes": optionally open a fresh session (start_new_session),
        // then arm voice capture so the user can speak hands-free. Mirrors CLI.
        void (async () => {
          // Multi-profile routing: the TUI is a single-profile process, so a
          // phrase enrolled by ANOTHER profile can't be routed here — surface
          // the switch command instead of starting voice on the wrong profile.
          const wakeProfile = ev.payload?.profile?.trim()
          const ownProfile = getUiState().info?.profile_name || 'default'

          if (wakeProfile && wakeProfile !== ownProfile) {
            sys(t('gatewayMsg.wake.otherProfile', wakeProfile))
            await rpc('wake.resume', {}).catch(() => undefined)

            return
          }

          if (ev.payload?.start_new_session !== false) {
            await newSession()
          }

          const sid = getUiState().sid

          if (!sid) {
            await rpc('wake.resume', {}).catch(() => undefined)

            return
          }

          setVoiceEnabled(true)
          // A shared-owner session's voice mode is the owner's per-session /voice state (T9), the
          // one voice.record gates on; the sidecar's voice.toggle flips only its global flag.
          await (gw.isCanonical
            ? gw.request('slash.exec', { command: 'voice on', session_id: sid })
            : rpc('voice.toggle', { action: 'on' }))
          await rpc('voice.record', { action: 'start', session_id: sid })
        })().catch((e: unknown) => {
          sys(t('gatewayMsg.wake.failed', rpcErrorMessage(e)))

          void rpc('wake.resume', {}).catch(() => undefined)
        })

        return
      }

      case 'gateway.start_timeout':
        reportGatewayStartTimeout(ev.payload?.stderr_tail, setStatus)

        return

      case 'gateway.protocol_error':
        setStatus(t('gatewayMsg.status.protocolWarning'))
        restoreStatusAfter(4000)

        if (!turnController.protocolWarned) {
          turnController.protocolWarned = true
          turnController.pushActivity(t('gatewayMsg.protocol.noiseDetected'), 'info')
        }

        if (ev.payload?.preview) {
          turnController.pushActivity(t('gatewayMsg.protocol.noise', String(ev.payload.preview).slice(0, 120)), 'info')
        }

        return

      case 'reasoning.delta':
        if (ev.payload?.text) {
          turnController.recordReasoningDelta(ev.payload.text, Boolean(ev.payload.verbose))
        }

        return

      case 'reasoning.available':
        turnController.recordReasoningAvailable(String(ev.payload?.text ?? ''), Boolean(ev.payload?.verbose))

        return

      case 'moa.reference':
        turnController.recordMoaReference(
          String(ev.payload?.label ?? 'reference'),
          String(ev.payload?.text ?? ''),
          typeof ev.payload?.index === 'number' ? ev.payload.index : undefined,
          typeof ev.payload?.count === 'number' ? ev.payload.count : undefined
        )

        return

      case 'moa.aggregating':
        // Spinner/status transition only — the aggregator's response follows
        // through the normal message stream. No committed transcript entry.
        return

      case 'moa.progress':
        // Live fan-out progress — one activity line, replaced in place as each
        // reference completes ("MoA: refs 2/3"), so the user sees movement
        // during the (potentially long) reference phase without transcript spam.
        if (typeof ev.payload?.refs_done === 'number' && typeof ev.payload?.refs_total === 'number') {
          turnController.pushActivity(
            t('gatewayMsg.moa.refs', String(ev.payload.refs_done), String(ev.payload.refs_total)),
            'info',
            'MoA'
          )
        }

        return

      case 'moa.phase':
        // Phase transition — currently only phase="aggregator" (fan-out done,
        // aggregator acting). Swap the progress line for aggregator copy.
        if (ev.payload?.phase === 'aggregator') {
          turnController.pushActivity(t('gatewayMsg.moa.aggregating'), 'info', 'MoA')
        }

        return

      case 'tool.generating':
        if (ev.payload?.name) {
          turnController.pushTrail(`drafting ${ev.payload.name}…`)
        }

        return

      case 'reaction':
        // Core-detected affection (ily / <3 / good bot): flash the ♥ and let the
        // pet celebrate. Same signal drives the desktop's floating hearts.
        flashGoodVibes()
        flashPet('jump')

        return

      case 'tool.start':
        if (!ev.payload) {
          return
        }

        turnController.recordToolStart(
          ev.payload.tool_id,
          ev.payload.name ?? 'tool',
          ev.payload.context ?? '',
          ev.payload.args_text ? stripAnsi(String(ev.payload.args_text)) : undefined,
          ev.payload.labels ?? undefined
        )

        return
      case 'tool.complete': {
        // The clarify tool finishing with its overlay still live means it was
        // abandoned (backend _block timed out, empty answer). A real answer
        // clears the overlay in answerClarifyQuestion() before this fires, so
        // this no-ops there.
        if (!ev.payload) {
          return
        }

        if (ev.payload.name === 'clarify') {
          flushAbandonedClarify()
        }

        const inlineDiffText =
          ev.payload.inline_diff && getUiState().inlineDiffs ? stripAnsi(String(ev.payload.inline_diff)).trim() : ''

        const resultText = ev.payload.result_text ? stripAnsi(String(ev.payload.result_text)) : undefined

        if (inlineDiffText) {
          turnController.recordInlineDiffToolComplete(
            inlineDiffText,
            ev.payload.tool_id,
            ev.payload.name,
            ev.payload.duration_s ?? undefined,
            resultText,
            ev.payload.labels ?? undefined
          )
        } else {
          turnController.recordToolComplete(ev.payload, resultText)
        }

        return turnController.pushImageSegment(ev.payload.image_path, ev.payload.tool_id)
      }

      case 'request.cancel': {
        // The backend withdrew a server→client request (timeout / interrupt /
        // session close): tear down whichever card carries that id. A clarify
        // that timed out is persisted as an abandoned prompt by tool.complete.
        const id = ev.payload?.id

        if (!id) {
          return
        }

        // A password/secret/vault card that timed out vanished silently; say
        // what happened and how to get it back. Clarify already records its
        // own "(timed out)" line via tool.complete.
        const timeoutNotice = promptTimeoutNotice(ev.payload?.method, ev.payload?.reason)

        if (timeoutNotice) {
          sys(timeoutNotice)
        }

        forgetServerRequest(id)
        patchOverlayState(prev => {
          const next = { ...prev }
          let changed = false

          for (const key of ['approval', 'clarify', ...SENSITIVE_PROMPTS] as const) {
            if (prev[key]?.requestId === id) {
              next[key] = null
              changed = true
            }
          }

          return changed ? next : prev
        })

        return
      }

      // Canonical gateways publish generation-bound shared controls as events
      // carrying `prompt_id` (see gatewayCanonicalEvents.ts).
      case 'clarify.request':
        openCanonicalClarify(ev, setStatus, ringPromptBell)

        return

      case 'approval.request':
        openCanonicalApproval(ev, setStatus, ringPromptBell)

        return

      case 'background.complete':
        if (!ev.payload) {
          return
        }

        dropBgTask(ev.payload.task_id)
        sys(`[bg ${ev.payload.task_id}] ${ev.payload.text}`)

        return

      case 'btw.complete':
        if (!ev.payload) {
          return
        }

        sys(`[btw${ev.payload.question ? ` "${ev.payload.question}"` : ''}] ${ev.payload.text}`)

        return

      case 'subagent.spawn_requested':
        // Child built but not yet running (waiting on ThreadPoolExecutor slot).
        // Preserve completed state if a later event races in before this one.
        if (!ev.payload) {
          return
        }

        turnController.upsertSubagent(ev.payload, c => (isTerminalStatus(c.status) ? {} : { status: 'queued' }))

        // First sign of delegation this turn → nudge toward /agents.
        maybeNudgeAgents()

        // Prime the status-bar HUD: fetch caps (once every 5s) so we can
        // warn as depth/concurrency approaches the configured ceiling.
        if (getDelegationState().maxSpawnDepth === null) {
          refreshDelegationStatus(true)
        } else {
          refreshDelegationStatus()
        }

        return

      case 'subagent.start':
        if (!ev.payload) {
          return
        }

        turnController.upsertSubagent(ev.payload, c => (isTerminalStatus(c.status) ? {} : { status: 'running' }))

        // `subagent.start` is the first delegation event the TUI reliably
        // receives (the delegate callback drops `spawn_requested` in the
        // CLI→gateway path), so nudge here too.  Once-per-turn guarded, so
        // hooking both events is safe.
        maybeNudgeAgents()

        return
      case 'subagent.thinking': {
        if (!ev.payload) {
          return
        }

        const text = String(ev.payload.text ?? '').trim()

        if (!text) {
          return
        }

        // Update-only: never resurrect subagents whose spawn_requested/start
        // we missed or that already flushed via message.complete.
        turnController.upsertSubagent(
          ev.payload,
          c => ({
            status: keepTerminalElseRunning(c.status),
            thinking: pushThinking(c.thinking, text)
          }),
          { createIfMissing: false }
        )

        return
      }

      case 'subagent.tool': {
        if (!ev.payload) {
          return
        }

        const line = formatToolCall(
          ev.payload.tool_name ?? 'delegate_task',
          ev.payload.tool_preview ?? ev.payload.text ?? ''
        )

        turnController.upsertSubagent(
          ev.payload,
          c => ({
            status: keepTerminalElseRunning(c.status),
            tools: pushTool(c.tools, line)
          }),
          { createIfMissing: false }
        )

        return
      }

      case 'subagent.progress': {
        if (!ev.payload) {
          return
        }

        const text = String(ev.payload.text ?? '').trim()

        if (!text) {
          return
        }

        turnController.upsertSubagent(
          ev.payload,
          c => ({
            notes: pushNote(c.notes, text),
            status: keepTerminalElseRunning(c.status)
          }),
          { createIfMissing: false }
        )

        return
      }

      case 'subagent.complete': {
        const done = ev.payload

        if (!done) {
          return
        }

        turnController.upsertSubagent(
          done,
          c => ({
            durationSeconds: done.duration_seconds ?? c.durationSeconds,
            status: normalizeSubagentStatus(done.status, 'completed'),
            summary: done.summary || done.text || c.summary
          }),
          { createIfMissing: false }
        )

        return
      }

      case 'message.delta':
        turnController.recordMessageDelta(ev.payload ?? ({} as MessageDeltaPayload))

        return
      case 'message.interim': {
        const text = ev.payload?.text

        if (typeof text === 'string' && text.trim()) {
          turnController.recordInterimMessage(text)
        }

        return
      }

      case 'message.complete': {
        // `/usage` on the shared gateway reads this admission's committed result.
        noteCanonicalCompletion(ev.session_id, (ev.payload as { admission_id?: unknown } | undefined)?.admission_id)

        const { finalMessages, finalText, interruptedReply, spokenText, wasInterrupted } =
          turnController.recordMessageComplete(ev.payload ?? {})

        // Ctrl+C sealed the reply before the agent stopped streaming: take the
        // persisted partial so the screen shows what state.db (and the next
        // request) holds.
        if (interruptedReply?.from === null) {
          appendMessage({ role: 'assistant', text: interruptedReply.to })
        } else if (interruptedReply) {
          const { from, to } = interruptedReply

          setHistoryItems(prev => {
            const at = prev.findLastIndex(m => m.role === 'assistant' && m.text === from)

            return at < 0 ? prev : prev.map((m, i) => (i === at ? { ...m, noAnswer: undefined, text: to } : m))
          })
        }

        if (!wasInterrupted) {
          const payload = ev.payload ?? {}
          // A failed turn with no reply: the backend's assistant-slot text is
          // "Error: <raw provider body>". Render the structured error_surface
          // (layer/code/retryable) as a plain title + Details + next step
          // instead; a partial reply keeps its streamed text.
          const failed = payload.status === 'error' && !payload.partial && isBareErrorText(finalText, payload.error)

          // Only the trailing bare-error slot is replaced; interim segments the
          // model streamed before the failure stay in the transcript.
          const msgs: Msg[] = failed
            ? [
                ...finalMessages.filter(
                  (m, i) =>
                    !(
                      i === finalMessages.length - 1 &&
                      m.role === 'assistant' &&
                      isBareErrorText(m.text, payload.error)
                    )
                ),
                { role: 'assistant', text: describeTurnFailure(payload) }
              ]
            : finalMessages.length
              ? finalMessages
              : [{ role: 'assistant', text: finalText }]

          markFailureNoAnswer(msgs, payload).forEach(appendMessage)

          readReplyAloud(gw, rpc, failed ? '' : spokenText, onVoiceError)

          // Pet beat: celebrate a finished plan, otherwise a clean-finish wave.
          flashPet(isTodoDone(getTurnState().todos) ? 'jump' : 'wave')

          ringCompleteBell()
        }

        writeHeldOutcomes(sys)
        setStatus('ready')

        noteCompletionWarning(ev.payload)

        if (ev.payload?.usage) {
          patchUiState(state => ({ ...state, usage: mergeUsageStable(state.usage, ev.payload!.usage ?? undefined) }))
        }

        // Billing wall (out of credits / payment required): open a proper
        // confirm dialog with the one recovery action, not a truncating status
        // notice. The transcript already carries the full provider guidance;
        // this is the actionable layer. Set AFTER recordMessageComplete() so the
        // turn-idle resetFlowOverlays() (which clears `confirm`) can't wipe it;
        // the top-of-loop guard already scopes this to the active session.
        confirmBillingWall(ev.payload, ctx)

        return
      }

      case 'error':
        handleErrorEvent(ev.payload, genericError && current?.execution_generation !== undefined, {
          panel,
          setStatus,
          sys
        })
    }
  }
}
