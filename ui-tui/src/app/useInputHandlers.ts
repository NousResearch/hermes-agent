import { forceRedraw, type Key, useInput } from '@hermes/ink'
import { sharedControlParams } from '@hermes/shared/gateway-canonical'
import type { ConfigSetResponse, SharedControlRespondResponse, VoiceRecordResponse } from '@hermes/shared/gateway-types'
import { applyCompletion } from '@hermes/shared/slash-input'
import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { DASHBOARD_TUI_MODE, NATIVE_MODE } from '../config/env.js'
import { DOUBLE_ESC_MS, TYPING_IDLE_MS } from '../config/timing.js'
import { freshCompletionRow } from '../hooks/useCompletion.js'
import { t } from '../i18n/runtime.js'
import {
  isAction,
  isCopyShortcut,
  isMac,
  isMacActionFallback,
  isShiftArrowChord,
  isVoiceToggleKey,
  type ShiftArrowEvent
} from '../lib/platform.js'
import { computePrecisionWheelStep, initPrecisionWheel } from '../lib/precisionWheel.js'
import { computeWheelStep, initWheelAccelForHost } from '../lib/wheelAccel.js'
import { closeWidget, dispatchWidgetInput } from '../sdk/host.js'

import { $agentDockCollapsed } from './agentRoster.js'
import {
  $backtrackPrime,
  $pendingRewind,
  cancelBacktrackPrime,
  cancelPendingRewind,
  primeBacktrack
} from './backtrackStore.js'
import { getInputSelection, placeInputCursor } from './inputSelectionStore.js'
import {
  type ComposerActions,
  type ComposerState,
  type GatewayRpc,
  type GatewayServices,
  type InputHandlerActions,
  type InputHandlerContext,
  type InputHandlerResult,
  type OverlayState,
  type UiState
} from './interfaces.js'
import {
  $clarifyPages,
  $isBlocked,
  $overlayState,
  capturePromptResponseGuard,
  hasSensitivePrompt,
  patchOverlayState,
  SENSITIVE_PROMPTS
} from './overlayStore.js'
import { togglePasteSections } from './pasteStore.js'
import { handlePromptSuggestionKey } from './promptSuggestionStore.js'
import { respondToServerRequest } from './serverRequestStore.js'
import { turnController } from './turnController.js'
import { patchTurnState } from './turnStore.js'
import { $uiState, getUiState } from './uiStore.js'

const isCtrl = (key: { ctrl: boolean }, ch: string, target: string) => key.ctrl && ch.toLowerCase() === target

export const shouldAllowIdleHotkeyExit = (dashboardTuiMode = DASHBOARD_TUI_MODE) => !dashboardTuiMode

/** Text or attachments in the composer: Ctrl+D must not exit over an unsent draft (#116443). */
export const composerHasDraft = (cState: { input: string; inputBuf: string[]; tokens?: unknown[] }): boolean =>
  Boolean(cState.input || cState.inputBuf.length || cState.tokens?.length)

export function handleInputSelectionClipboard(
  selection: ReturnType<typeof getInputSelection>,
  action: 'copy' | 'cut'
): boolean {
  if (!selection || selection.end <= selection.start) {
    return false
  }

  selection[action]()

  return true
}

export function handleIdleHotkeyExit(
  actions: Pick<InputHandlerActions, 'die' | 'sys'>,
  dashboardTuiMode = DASHBOARD_TUI_MODE,
  requestDashboardNewSession?: () => void
) {
  if (!shouldAllowIdleHotkeyExit(dashboardTuiMode)) {
    requestDashboardNewSession?.()

    return actions.sys(t('session.input.dashboardNewSession'))
  }

  return actions.die()
}

export type CtrlCComposerAction = 'clear' | 'interrupt' | 'exit'

/**
 * Ctrl+C (and terminals that rewrite Cmd+C to it) is clear / interrupt / exit
 * in that order. A non-empty composer always wins — mid-stream, the chord
 * used to interrupt the turn even when the user was trying to dump a draft.
 */
export function resolveCtrlCComposerAction(opts: {
  busy: boolean
  hasDraft: boolean
  hasSession: boolean
}): CtrlCComposerAction {
  if (opts.hasDraft) {
    return 'clear'
  }

  if (opts.busy && opts.hasSession) {
    return 'interrupt'
  }

  return 'exit'
}

export type DoubleEscAction = 'clear' | 'interrupt' | 'none'

/**
 * Double-Esc (#62478): while a turn runs with no draft in the composer, the
 * second Esc interrupts it — the same path Ctrl+C and /stop use. A single Esc
 * never cancels work, and the idle composer keeps the existing discard-only
 * behaviour, so a draft always clears instead of interrupting.
 */
export function resolveDoubleEscAction(opts: {
  busy: boolean
  hasDraft: boolean
  hasSession: boolean
}): DoubleEscAction {
  if (opts.hasDraft) {
    return 'clear'
  }

  if (opts.busy && opts.hasSession) {
    return 'interrupt'
  }

  return 'none'
}

/** An Esc on an idle, empty composer with no overlay is a backtrack Esc: the first primes, the
 * second opens transcript browsing (`/rewind`). Never mid-turn (that Esc Esc interrupts) or with a
 * draft (that one discards it). */
export function shouldOpenRewindOnDoubleEsc(opts: {
  blocked: boolean
  busy: boolean
  canonical: boolean
  hasDraft: boolean
  hasSession: boolean
}): boolean {
  return opts.canonical && opts.hasSession && !opts.busy && !opts.hasDraft && !opts.blocked
}

/** The second Esc of a double-Esc: interrupt a busy turn or discard a draft. True when it acted. */
function runDoubleEsc(o: {
  actions: InputHandlerContext['actions']
  cActions: ComposerActions
  cState: ComposerState
  gw: GatewayServices['gw']
  isBlocked: boolean
  live: UiState
}): boolean {
  const { actions, cActions, cState, gw, isBlocked, live } = o
  const hasDraft = Boolean(cState.input || cState.inputBuf.length)
  const escAction = resolveDoubleEscAction({ busy: live.busy, hasDraft, hasSession: Boolean(live.sid) })

  // Draft discard keeps its above-isBlocked placement (#116443): the prompt overlays must not
  // swallow discarding an unsent draft. The interrupt does NOT — an approval/clarify overlay owns
  // Esc/Ctrl+C until answered, so it only fires with no overlay up.
  if (escAction === 'interrupt' && live.sid && !isBlocked) {
    void turnController.interruptTurn(
      { appendMessage: actions.appendMessage, gw, sid: live.sid, sys: actions.sys },
      { userStop: true }
    )

    return true
  }

  if (escAction === 'clear') {
    if (cState.input.trim()) {
      cActions.pushHistory(cState.input)
    }

    cActions.clearIn()
    // Esc Esc over the prefilled prompt also drops the armed edit.
    cancelPendingRewind(actions.sys)

    return true
  }

  return false
}

/** Backtrack Esc: the second one while primed opens browsing (or says there is nothing to edit);
 * otherwise an eligible Esc primes. True when it acted. */
function runBacktrackEsc(o: {
  actions: InputHandlerContext['actions']
  cState: ComposerState
  gw: GatewayServices['gw']
  hasSelection: boolean
  isBlocked: boolean
  live: UiState
}): boolean {
  const { actions, cState, gw, live } = o

  // A transcript selection and a queue edit (even one whose text was erased) keep their Esc below:
  // clear the selection, cancel the queue edit.
  const eligible = shouldOpenRewindOnDoubleEsc({
    blocked: o.isBlocked || o.hasSelection || cState.queueEditIdx !== null,
    busy: live.busy,
    canonical: gw.isCanonical,
    hasDraft: Boolean(cState.input || cState.inputBuf.length),
    hasSession: Boolean(live.sid)
  })

  if (!eligible || !live.sid) {
    cancelBacktrackPrime()

    return false
  }

  const prime = $backtrackPrime.get()
  // An armed edit whose text was erased: the second Esc cancels it, never opens browsing (the
  // next ordinary message would otherwise still rewind). Its hint stays up meanwhile.
  const armed = Boolean($pendingRewind.get())

  if (prime?.sid !== live.sid) {
    // Counted from the transcript already on screen (no RPC on a reflex key), so the hint only
    // shows with an earlier prompt to go back to; browsing itself still reads the owner's rows.
    primeBacktrack(live.sid, armed ? 0 : actions.countPrompts())

    return true
  }

  cancelBacktrackPrime()

  if (armed) {
    cancelPendingRewind(actions.sys)

    return true
  }

  // `/rewind` reads the owner's rows and says `No previous message to edit.` when there are none.
  actions.openBacktrack()

  return true
}

/** Esc: voice binding, then the double-Esc interrupt/discard, then backtrack. Any other key ends a
 * primed backtrack (and then acts normally). True when the key was consumed. */
export function handleEscBacktrack(
  o: Parameters<typeof runDoubleEsc>[0] & {
    hasSelection: boolean
    isDouble: boolean
    isEsc: boolean
    isVoiceKey: boolean
  }
): boolean {
  if (!o.isEsc || o.isVoiceKey) {
    cancelBacktrackPrime()

    return false
  }

  if (o.isDouble && runDoubleEsc(o)) {
    cancelBacktrackPrime()

    return true
  }

  return runBacktrackEsc(o)
}

/** The draft with the highlighted row applied, or null while the menu is behind the text. Letters and Tab can
 *  share one stdin read, so the draft is read live: the last render may not have them yet. */
function tabCompletion({ liveInputRef, state }: Pick<InputHandlerContext['composer'], 'liveInputRef' | 'state'>) {
  const typed = liveInputRef?.current ?? state.input
  const row = freshCompletionRow(state, typed)

  return row?.text ? applyCompletion(typed, row.text, state.compReplace) : null
}

/** A painted next-prompt suggestion answers Tab/→ first (its Esc hides it and falls through), then
 * Esc backtrack. True when the key was consumed. */
function handleLeadKeys(
  key: Key,
  composer: Pick<InputHandlerContext['composer'], 'ghostApiRef' | 'liveInputRef' | 'suggestion'>,
  o: Parameters<typeof handleEscBacktrack>[0]
): boolean {
  const suggestion = o.isVoiceKey ? null : composer.suggestion
  const liveDraft = composer.liveInputRef?.current ?? o.cState.input
  const ghostApi = composer.ghostApiRef?.current ?? null

  if (ghostApi?.isSubmitPending()) {
    return false
  }

  return (
    handlePromptSuggestionKey(
      key,
      suggestion,
      o.cState.completions.length > 0,
      ghostApi ? ghostApi.acceptText : o.cActions.setInput,
      liveDraft,
      o.cState.input,
      ghostApi ? ghostApi.isCaretAtEnd() : liveDraft.length === 0,
      ghostApi ? ghostApi.canPaintSuffix : undefined
    ) || handleEscBacktrack(o)
  )
}

/**
 * Approval / clarify / confirm overlays mount their own `useInput` handlers
 * for the in-prompt keys (arrows, numbers, Enter, sometimes Esc).  The global
 * input handler used to early-return for any other key while one of those
 * overlays was up, which silently disabled transcript scrolling — the user
 * couldn't read context above the prompt that the prompt itself was asking
 * about.  Returns true when the key is a transcript-scroll input that should
 * fall through to the global scroll handlers even while a prompt is active.
 *
 * Modifier-held wheel (precision mode) is included — a user who wants to
 * scroll a single line at a time during a prompt expects it to work.
 */
/** ↑/k and ↓/j (no modifiers) while browsing: one transcript row. */
export const browseScrollRow = (
  ch: string,
  key: { ctrl: boolean; downArrow: boolean; meta: boolean; shift: boolean; upArrow: boolean }
) => (key.ctrl || key.meta || key.shift ? 0 : key.upArrow || ch === 'k' ? -1 : key.downArrow || ch === 'j' ? 1 : 0)

export function shouldFallThroughForScroll(
  key: {
    downArrow: boolean
    meta?: boolean
    pageDown: boolean
    pageUp: boolean
    shift: boolean
    upArrow: boolean
    wheelDown: boolean
    wheelUp: boolean
  },
  questionPager = false,
  event?: ShiftArrowEvent
): boolean {
  if (key.wheelUp || key.wheelDown) {
    return true
  }

  // Alt+PgUp/PgDn page a long clarify question; only plain PgUp/PgDn scroll the transcript behind it.
  if (key.pageUp || key.pageDown) {
    return !(questionPager && key.meta)
  }

  if (isShiftArrowChord(key, event)) {
    return true
  }

  return false
}

export function applyVoiceRecordResponse(
  response: null | VoiceRecordResponse,
  starting: boolean,
  voice: Pick<InputHandlerContext['voice'], 'setProcessing' | 'setRecording'>,
  sys: (text: string) => void
) {
  if (!starting || response?.status === 'recording') {
    return
  }

  voice.setRecording(false)

  if (response?.status === 'busy') {
    voice.setProcessing(true)
    sys(t('session.input.voiceStillTranscribing'))
  } else {
    voice.setProcessing(false)
  }
}

type SensitivePrompt = (typeof SENSITIVE_PROMPTS)[number]

const DISMISSED_PROMPT_NOTICE: { [K in SensitivePrompt]: (req: NonNullable<OverlayState[K]>) => string } = {
  sudo: () => t('session.input.sudoCancelled'),
  secret: () => t('session.input.secretCancelled'),
  vaultUnlock: req => t('session.input.vaultStaysLocked', req.displayName),
  vaultSaveLogin: req => t('session.input.loginNotSaved', req.site),
  vaultCode: req => t('session.input.codeSkipped', req.site)
}

const dismissedNotice = <K extends SensitivePrompt>(key: K, req: NonNullable<OverlayState[K]>) =>
  DISMISSED_PROMPT_NOTICE[key](req)

/** Decline the open credential prompt with an empty value so the blocked tool resolves now. */
export function dismissSensitivePrompt(
  overlay: Pick<OverlayState, SensitivePrompt>,
  rpc: GatewayRpc,
  sys: (text: string) => void
) {
  for (const key of SENSITIVE_PROMPTS) {
    const req = overlay[key]

    if (req) {
      patchOverlayState({ [key]: null })
      sys(dismissedNotice(key, req))
      respondToServerRequest(req.requestId, { value: '' })

      return
    }
  }
}

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value))

export function shouldDetachEditedHistoryInput(historyIdx: null | number, history: readonly string[], value: string) {
  return historyIdx !== null && value !== history[historyIdx]
}

/** Ctrl+<letter> chords that act without disturbing a typed draft. */
const CTRL_CHORDS: Record<string, (composer: InputHandlerContext['composer']) => void> = {
  // Ctrl+O opens the model picker — the same overlay `/model` opens, but
  // reachable without clearing what you've typed to run the command. Works
  // mid-stream: picking a model writes the session model (config.set), which
  // the next turn reads while the in-flight turn keeps streaming.
  o: () => patchOverlayState({ modelPicker: true }),
  // Ctrl+P expands the paste chip at the cursor into editable text, or folds
  // it back. With no chip in the composer it opens/closes the paste sections
  // of messages already sent.
  p: ({ actions, state }) =>
    void (actions.togglePaste(getInputSelection()?.cursor ?? state.input.length) || togglePasteSections()),
  t: () => patchOverlayState({ agents: true, agentsInitialHistoryIndex: 0 })
}

/** Keys while the text pager (`overlay.pager`) is open: scroll, page, jump, close. */
function handlePagerKey(ch: string, key: Key, pagerPageSize: number) {
  if (key.escape || isCtrl(key, ch, 'c') || ch === 'q') {
    return patchOverlayState({ pager: null })
  }

  const move = (delta: number | 'top' | 'bottom') =>
    patchOverlayState(prev => {
      if (!prev.pager) {
        return prev
      }

      const { lines, offset } = prev.pager
      const max = Math.max(0, lines.length - pagerPageSize)
      const step = delta === 'top' ? -lines.length : delta === 'bottom' ? lines.length : delta
      const next = Math.max(0, Math.min(offset + step, max))

      return next === offset ? prev : { ...prev, pager: { ...prev.pager, offset: next } }
    })

  if (key.upArrow || ch === 'k') {
    return move(-1)
  }

  if (key.downArrow || ch === 'j') {
    return move(1)
  }

  if (key.pageUp || ch === 'b') {
    return move(-pagerPageSize)
  }

  if (ch === 'g') {
    return move('top')
  }

  if (ch === 'G') {
    return move('bottom')
  }

  if (key.return || ch === ' ' || key.pageDown) {
    patchOverlayState(prev => {
      if (!prev.pager) {
        return prev
      }

      const { lines, offset } = prev.pager
      const max = Math.max(0, lines.length - pagerPageSize)

      // Auto-close only when already at the last page — otherwise clamp
      // to `max` so the offset matches what the line/page-back handlers
      // can reach (prevents a snap-back jump on the next ↑/↓/PgUp).
      return offset >= max
        ? { ...prev, pager: null }
        : { ...prev, pager: { ...prev.pager, offset: Math.min(offset + pagerPageSize, max) } }
    })
  }
}

export function useInputHandlers(ctx: InputHandlerContext): InputHandlerResult {
  const { actions, composer, gateway, terminal, voice, wheelStep } = ctx
  const { actions: cActions, refs: cRefs, state: cState } = composer

  const overlay = useStore($overlayState)
  const isBlocked = useStore($isBlocked)
  const pagerPageSize = Math.max(5, (terminal.stdout?.rows ?? 24) - 6)
  const scrollIdleTimer = useRef<null | ReturnType<typeof setTimeout>>(null)

  // Wheel accel ported from claude-code: inter-event timing drives step size,
  // direction flips reset. wheelStep (WHEEL_SCROLL_STEP) is the base; final
  // rows = wheelStep × accelMult. State mutates in place across renders.
  const wheelAccelRef = useRef(initWheelAccelForHost())

  const precisionWheelRef = useRef(initPrecisionWheel())

  useEffect(() => () => clearTimeout(scrollIdleTimer.current ?? undefined), [])

  const scrollTranscript = (delta: number) => {
    if (getUiState().busy) {
      turnController.boostStreamingForScroll()
      clearTimeout(scrollIdleTimer.current ?? undefined)
      scrollIdleTimer.current = setTimeout(() => {
        scrollIdleTimer.current = null
        turnController.relaxStreaming()
      }, TYPING_IDLE_MS)
    }

    terminal.scrollWithSelection(delta)
  }

  const copySelection = () => {
    // ink's copySelection() already calls setClipboard() which handles
    // pbcopy (macOS), wl-copy/xclip (Linux), tmux, and OSC 52 fallback.
    terminal.selection.copySelection()
  }

  const clearSelection = () => {
    terminal.selection.clearSelection()
  }

  const cancelOverlayFromCtrlC = () => {
    if (overlay.clarify) {
      return actions.cancelClarify()
    }

    if (overlay.rewind) {
      return patchOverlayState({ rewind: null })
    }

    if (overlay.approval) {
      const fresh = capturePromptResponseGuard('approval', overlay.approval)

      if (!fresh()) {
        return
      }

      const settle = () => {
        patchOverlayState({ approval: null })
        patchTurnState({ outcome: t('session.approval.denied') })
      }

      // Canonical shared controls deny through the generation-bound RPC; a
      // legacy server→client request resolves its response frame locally.
      if (overlay.approval.sharedControl) {
        return gateway
          .rpc<SharedControlRespondResponse>('approval.respond', {
            choice: 'deny',
            ...sharedControlParams(overlay.approval)
          })
          .then(r => r && fresh() && settle())
      }

      respondToServerRequest(overlay.approval.requestId, { choice: 'deny' })
      settle()

      return
    }

    // The connection card has no local dismissal: the operation belongs to the running turn, so
    // ending the turn is what settles it (as `interrupt`) and closes the card.
    if (overlay.connection) {
      const sid = getUiState().sid

      if (!sid) {
        return
      }

      return turnController.interruptTurn({
        appendMessage: actions.appendMessage,
        gw: gateway.gw,
        sid,
        sys: actions.sys
      })
    }

    if (hasSensitivePrompt(overlay)) {
      return dismissSensitivePrompt(overlay, gateway.rpc, actions.sys)
    }

    if (overlay.modelPicker) {
      return patchOverlayState({ modelPicker: false })
    }

    if (overlay.petPicker) {
      return patchOverlayState({ petPicker: false })
    }

    if (overlay.billing) {
      return patchOverlayState({ billing: null })
    }

    if (overlay.subscription) {
      return patchOverlayState({ subscription: null })
    }

    const closeableOverlays = ['skillsHub', 'pluginsHub', 'connectors', 'mail', 'sessions', 'agents', 'journey'] as const
    for (const key of closeableOverlays) {
      if (overlay[key]) {
        return patchOverlayState({ [key]: false })
      }
    }

    if (overlay.widget) {
      return closeWidget()
    }
  }

  const cycleQueue = (dir: 1 | -1) => {
    const len = cState.queuedDisplay.length

    if (!len) {
      return false
    }

    const index = cState.queueEditIdx === null ? (dir > 0 ? 0 : len - 1) : (cState.queueEditIdx + dir + len) % len

    // A queue edit replaces the composer text and Enter resends that queue item: an armed backtrack
    // edit no longer applies, or Enter would rewind history and send the queued text in its place.
    cancelPendingRewind(actions.sys)
    cActions.setQueueEdit(index)
    cActions.setHistoryIdx(null)
    cRefs.historyDraftCursorRef.current = null
    cActions.setInput(cActions.queueDraft(index))

    return true
  }

  const cycleHistory = (dir: 1 | -1) => {
    const h = cRefs.historyRef.current
    const cur = cState.historyIdx

    if (dir < 0) {
      if (!h.length) {
        return false
      }

      if (cur === null) {
        cRefs.historyDraftRef.current = cState.input
        const live = getInputSelection()
        const liveCursor =
          live?.value === cState.input ? (live.editCursor ?? live.cursor) : cState.input.length

        cRefs.historyDraftCursorRef.current = clamp(liveCursor, 0, cState.input.length)
      }

      const index = cur === null ? h.length - 1 : Math.max(0, cur - 1)

      cActions.setHistoryIdx(index)
      cActions.setQueueEdit(null)
      cActions.setInput(h[index] ?? '')

      return true
    }

    if (cur === null) {
      return false
    }

    const next = cur + 1

    if (next >= h.length) {
      const draft = cRefs.historyDraftRef.current
      const savedCursor = cRefs.historyDraftCursorRef.current

      cRefs.historyDraftCursorRef.current = null
      cActions.setHistoryIdx(null)

      if (savedCursor !== null) {
        placeInputCursor(draft, clamp(savedCursor, 0, draft.length))
      }

      cActions.setInput(draft)
    } else {
      cActions.setHistoryIdx(next)
      cActions.setInput(h[next] ?? '')
    }

    return true
  }

  // CLI parity: Ctrl+B toggles a VAD-bounded push-to-talk capture
  // (NOT the voice-mode umbrella bit). The mode is enabled via /voice on;
  // Ctrl+B while the mode is off sys-nudges the user. While the mode is
  // on, the first press starts a single VAD-bounded capture
  // (gateway -> start_continuous(auto_restart=false), VAD auto-stop ->
  // transcribe -> idle), a subsequent press stops and transcribes it.
  // The gateway publishes voice.status + voice.transcript events that
  // createGatewayEventHandler turns into UI badges and composer injection.
  const voiceRecordToggle = () => {
    if (!voice.enabled) {
      return actions.sys(t('session.input.voiceModeOff'))
    }

    const starting = !voice.recording
    const action = starting ? 'start' : 'stop'

    // Optimistic UI — flip the REC badge immediately so the user gets
    // feedback while the RPC round-trips; the voice.status event is the
    // authoritative source and may correct us.
    if (starting) {
      voice.setRecording(true)
    } else {
      voice.setRecording(false)
      voice.setProcessing(false)
    }

    gateway
      .rpc<VoiceRecordResponse>('voice.record', { action, session_id: getUiState().sid })
      .then(r => applyVoiceRecordResponse(r, starting, voice, actions.sys))
      .catch((e: Error) => {
        // Revert optimistic UI on failure.
        if (starting) {
          voice.setRecording(false)
        }

        actions.sys(t('session.input.voiceError', e.message))
      })
  }

  // Double-Esc discards the draft, matching Claude Code / Gemini CLI. It
  // sits above the isBlocked early-return so a prompt overlay cannot swallow
  // it. Ctrl+C now clears a non-empty composer even mid-stream; Esc Esc is
  // still the dedicated discard (pushes the draft to history so Up recalls it).
  // On an idle, empty composer Esc primes backtrack and a second Esc browses.
  const lastEscRef = useRef(0)

  // A primed backtrack ends when a turn starts; a session switch also drops an armed edit.
  useEffect(
    () =>
      $uiState.listen((next, prev) => {
        if (next.sid !== prev.sid) {
          cancelPendingRewind()
        }

        if (next.busy || next.sid !== prev.sid) {
          cancelBacktrackPrime()
        }
      }),
    []
  )

  const promptOverlay =
    overlay.approval ||
    overlay.billing ||
    overlay.clarify ||
    overlay.confirm ||
    overlay.connection ||
    overlay.rewind ||
    overlay.subscription

  useInput((ch, key, event) => {
    const shiftArrow = isShiftArrowChord(key, event)
    const navigateCompletions =
      (key.upArrow || key.downArrow) && cState.completions.length && cState.input && cState.historyIdx === null

    // A local key can precede TextInput's batched onChange. Cancel a delayed
    // Enter now, before a paste or restore can send through that window.
    if (!key.return && cRefs.inputGeneration && (navigateCompletions || !shouldFallThroughForScroll(key, false, event))) {
      cRefs.inputGeneration.current++
    }

    const live = getUiState()
    const isVoiceKey = key.escape && isVoiceToggleKey(key, ch, voice.recordKey)
    const now = Date.now()
    // Escape-configured voice bindings (ctrl/alt/super+escape PTT) must win
    // over the double-Esc interrupt, exactly as they win over the generic
    // Esc handlers below — two quick PTT presses are a stop/start pair,
    // not an interrupt.
    const isDouble = key.escape && !isVoiceKey && now - lastEscRef.current <= DOUBLE_ESC_MS

    if (key.escape) {
      lastEscRef.current = isDouble || isVoiceKey ? 0 : now
    }

    const leadHandled = handleLeadKeys(key, composer, {
      actions,
      cActions,
      cState,
      gw: gateway.gw,
      hasSelection: terminal.hasSelection,
      isBlocked,
      isDouble,
      isEsc: key.escape,
      isVoiceKey,
      live
    })

    if (leadHandled) {
      return
    }

    if (isBlocked) {
      // When approval/clarify/confirm overlays are active, their own useInput
      // handlers must receive keystrokes (arrow keys, numbers, Enter).  Only
      // intercept Ctrl+C here so the user can deny/dismiss — all other keys
      // fall through to the component-level handlers.
      //
      // Scroll inputs (wheel / PageUp / PageDown / Shift+↑↓) are special:
      // they must reach the transcript scroll handlers below even with a
      // prompt up.  Long-thread context the prompt is asking about often
      // lives above the visible viewport, and being unable to read it while
      // answering felt like the prompt had locked the entire UI.  Explicitly
      // skip the prompt-overlay early-return for scroll keys so they fall
      // through to the wheel / PageUp / Shift+arrow handlers below.
      const fallThroughForScroll = promptOverlay && shouldFallThroughForScroll(key, $clarifyPages.get() > 1, event)

      // Default-mode backtrack browses the real transcript: ↑↓/jk scroll it a row.
      const browseRow = $overlayState.get().rewind && !NATIVE_MODE ? browseScrollRow(ch, key) : 0

      if (browseRow) {
        return scrollTranscript(browseRow)
      }

      if (promptOverlay && !fallThroughForScroll) {
        if (isCtrl(key, ch, 'c')) {
          cancelOverlayFromCtrlC()
        }

        return
      }

      if (overlay.pager) {
        return handlePagerKey(ch, key, pagerPageSize)
      }

      // Widget apps (SDK): the active app owns every key while open. This
      // supersedes the demo-only handleStackedModalInput routing from #68999
      // — grid-test/dialog are now widget apps, so the topmost-modal-owns-
      // input contract is enforced structurally by the single active widget.
      if (overlay.widget && dispatchWidgetInput({ ch, key })) {
        return
      }

      if (isCtrl(key, ch, 'c') || (key.escape && hasSensitivePrompt(overlay))) {
        cancelOverlayFromCtrlC()
      }

      // When a prompt overlay is up and the user pressed a scroll key, fall
      // through to the global scroll handlers below instead of returning.
      // Otherwise nothing above this comment matched, and there's nothing
      // useful to do for an arbitrary key while blocked.
      if (!fallThroughForScroll) {
        return
      }
    }

    if (navigateCompletions) {
      const len = cState.completions.length

      cActions.setCompIdx(i => (key.upArrow ? (i - 1 + len) % len : (i + 1) % len))

      return
    }

    if (key.wheelUp || key.wheelDown) {
      const dir: -1 | 1 = key.wheelUp ? -1 : 1
      const now = Date.now()
      // Modifier-held wheel = precision mode: one row per frame, no accel.
      // Smooth mice / trackpads emit tiny same-frame bursts; coalesce those
      // without the old 80ms throttle that made opt-scroll feel stepped.
      // SGR/X10 mouse encoding only carries shift/meta/ctrl bits; Cmd on
      // macOS is intercepted by the terminal, so we honor Option (meta) on
      // Mac / Alt (meta) on Win+Linux / Ctrl as a portable fallback. Shift
      // is reserved for selection extension.
      const hasModifier = key.meta || key.ctrl
      const precision = computePrecisionWheelStep(precisionWheelRef.current, dir, hasModifier, now)

      if (precision.active) {
        // Entering precision mode must discard any accelerated wheel state;
        // otherwise the next normal wheel event inherits stale momentum.
        if (precision.entered) {
          wheelAccelRef.current = initWheelAccelForHost()
        }

        return precision.rows ? scrollTranscript(dir * wheelStep) : undefined
      }

      // 0 = direction-flip bounce deferred; skip the no-op scroll.
      const rows = computeWheelStep(wheelAccelRef.current, dir, now)

      return rows ? scrollTranscript(dir * rows * wheelStep) : undefined
    }

    if (shiftArrow) {
      return scrollTranscript(key.upArrow ? -1 : 1)
    }

    if (key.pageUp || key.pageDown) {
      // Half-viewport keeps 50% continuity and stays under Ink's
      // `delta < innerHeight` DECSTBM fast-path threshold.
      const viewport = terminal.scrollRef.current?.getViewportHeight() ?? Math.max(6, (terminal.stdout?.rows ?? 24) - 8)
      const step = Math.max(4, Math.floor(viewport / 2))

      return scrollTranscript(key.pageUp ? -step : step)
    }

    // Escape-based voice bindings (ctrl/alt/super+escape) must win before the
    // generic Esc handlers below; otherwise queue-edit cancel / selection-clear
    // would swallow the chord and /voice would advertise a shortcut that never
    // actually toggles recording in those UI states.
    if (key.escape && isVoiceToggleKey(key, ch, voice.recordKey)) {
      return voiceRecordToggle()
    }

    // Queue-edit cancel beats selection-clear for plain Esc: the queue header
    // explicitly promises "Esc cancel", so honoring it takes priority over the
    // implicit selection-dismissal convention. Without an active edit, fall through.
    if (key.escape && cState.queueEditIdx !== null) {
      return cActions.clearIn()
    }

    if (key.escape && terminal.hasSelection) {
      return clearSelection()
    }

    if (key.upArrow && !cState.inputBuf.length) {
      const inputSel = getInputSelection()
      const hasSelection = Boolean(inputSel && inputSel.start !== inputSel.end)
      const cursor = inputSel && !hasSelection ? inputSel.start : null

      const noLineAbove = hasSelection
        ? false
        : inputSel?.canMoveVisualRow
          ? !inputSel.canMoveVisualRow(-1)
          : !cState.input || (cursor !== null && cState.input.lastIndexOf('\n', Math.max(0, cursor - 1)) < 0)

      if (noLineAbove) {
        if (cycleQueue(1) || cycleHistory(-1)) {
          event.stopImmediatePropagation?.()
        }

        return
      }
    }

    if (key.downArrow && !cState.inputBuf.length) {
      const inputSel = getInputSelection()
      const hasSelection = Boolean(inputSel && inputSel.start !== inputSel.end)
      const cursor = inputSel && !hasSelection ? inputSel.start : null
      const noLineBelow = hasSelection
        ? false
        : inputSel?.canMoveVisualRow
          ? !inputSel.canMoveVisualRow(1)
          : !cState.input || (cursor !== null && cState.input.indexOf('\n', cursor) < 0)

      if (noLineBelow) {
        if (cycleQueue(-1) || cycleHistory(1)) {
          event.stopImmediatePropagation?.()
        }

        return
      }
    }

    if (isCopyShortcut(key, ch)) {
      if (terminal.hasSelection) {
        return copySelection()
      }

      const inputSel = getInputSelection()

      if (handleInputSelectionClipboard(inputSel, 'copy')) {
        return
      }

      // On macOS, Cmd+C with no selection is a no-op (Ctrl+C below handles interrupt).
      // On non-macOS, isAction uses Ctrl, so fall through to interrupt/clear/exit.
      if (isMac) {
        return
      }
    }

    if (isCtrl(key, ch, 'x') && handleInputSelectionClipboard(getInputSelection(), 'cut')) {
      return
    }

    if (isCtrl(key, ch, 'x') && cState.queueEditIdx !== null) {
      cActions.removeQueue(cState.queueEditIdx)

      return cActions.clearIn()
    }

    if (isCtrl(key, ch, 'x')) {
      return patchOverlayState({ sessions: true })
    }

    // Ctrl+R / F7 toggle only changes the live-work dock preview; it does not
    // open the monitor or move composer focus. Ctrl+R is the reliable fallback
    // on macOS terminals that reserve the function row for hardware controls.
    if (
      ((event.keypress.name === 'f7' && !key.ctrl) || isCtrl(key, ch, 'r')) &&
      !key.meta &&
      !key.shift &&
      !key.super
    ) {
      $agentDockCollapsed.set(!$agentDockCollapsed.get())

      return
    }

    const chord = key.ctrl ? CTRL_CHORDS[ch.toLowerCase()] : undefined

    if (chord) {
      return chord(composer)
    }

    if (key.ctrl && ch.toLowerCase() === 'c') {
      const ctrlC = resolveCtrlCComposerAction({
        busy: live.busy,
        hasDraft: Boolean(cState.input || cState.inputBuf.length),
        hasSession: Boolean(live.sid)
      })

      if (ctrlC === 'clear') {
        cancelPendingRewind(actions.sys)

        return cActions.clearIn()
      }

      if (ctrlC === 'interrupt' && live.sid) {
        return turnController.interruptTurn({
          appendMessage: actions.appendMessage,
          gw: gateway.gw,
          sid: live.sid,
          sys: actions.sys
        }, { userStop: true })
      }

      // An armed edit whose text was erased: this press cancels it and never exits.
      if (cancelPendingRewind(actions.sys)) {
        return
      }

      return handleIdleHotkeyExit(actions, DASHBOARD_TUI_MODE, () => {
        gateway.gw.publishLocalEvent({
          payload: { reason: 'idle_exit_hotkey' },
          session_id: live.sid ?? undefined,
          type: 'dashboard.new_session_requested'
        })
      })
    }

    // Ctrl+D is the terminal EOF convention: exit only from an empty composer, on every
    // platform (macOS's action modifier is Cmd, which Ghostty consumes for split panes).
    if ((isAction(key, ch, 'd') || isMacActionFallback(key, ch, 'd')) && !composerHasDraft(cState)) {
      return handleIdleHotkeyExit(actions, DASHBOARD_TUI_MODE, () => {
        gateway.gw.publishLocalEvent({
          payload: { reason: 'idle_exit_hotkey' },
          session_id: live.sid ?? undefined,
          type: 'dashboard.new_session_requested'
        })
      })
    }

    if (isAction(key, ch, 'l')) {
      clearSelection()
      forceRedraw(terminal.stdout ?? process.stdout)

      return
    }

    if (isVoiceToggleKey(key, ch, voice.recordKey)) {
      return voiceRecordToggle()
    }

    // Cmd/Ctrl+G, plus Alt+G fallback for VSCode/Cursor (they bind the
    // primary keystroke to "Find Next" before the TUI sees it; Alt+G
    // arrives as meta+g across platforms).
    if (ch.toLowerCase() === 'g' && (isAction(key, ch, 'g') || key.meta)) {
      return void cActions.openEditor().catch((err: unknown) => {
        actions.sys(
          err instanceof Error
            ? t('session.input.failedToOpenEditorWith', err.message)
            : t('session.input.failedToOpenEditor')
        )
      })
    }

    // shift-tab flips yolo without spending a turn (claude-code parity)
    if (key.shift && key.tab && !cState.completions.length) {
      if (!live.sid) {
        return void actions.sys(t('session.input.yoloNeedsSession'))
      }

      // gateway.rpc swallows errors with its own sys() message and resolves to null,
      // so we only speak when it came back with a real shape. null = rpc already spoke.
      return void gateway.rpc<ConfigSetResponse>('config.set', { key: 'yolo', session_id: live.sid }).then(r => {
        if (r?.value === '1') {
          return actions.sys(t('session.input.yoloOn'))
        }

        if (r?.value === '0') {
          return actions.sys(t('session.input.yoloOff'))
        }

        if (r) {
          actions.sys(t('session.input.yoloToggleFailed'))
        }
      })
    }

    if (key.tab && cState.completions.length) {
      const next = tabCompletion(composer)

      if (next !== null) {
        cActions.setInput(next)
      }

      return
    }

    if (isAction(key, ch, 'k') && cRefs.queueRef.current.length && live.sid) {
      const next = cActions.dequeue(true)

      if (next) {
        cActions.setQueueEdit(null)
        actions.dispatchSubmission(next)
      }
    }
  })

  return { pagerPageSize }
}
