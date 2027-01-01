import type { MouseTrackingMode, ScrollBoxHandle } from '@hermes/ink'
import type { Usage } from '@hermes/shared/gateway-events'
import type {
  BillingCardInfo,
  BillingMutationResponse,
  BillingStateResponse,
  SessionCloseResponse,
  SessionInfo,
  SubscriptionPreviewResponse,
  SubscriptionStateResponse,
  SubscriptionUpgradeResponse
} from '@hermes/shared/gateway-types'
import type { MutableRefObject, ReactNode, RefObject, SetStateAction } from 'react'

import type { PasteEvent } from '../components/textInput.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { QueueItem } from '../hooks/useQueue.js'
import type { ParsedVoiceRecordKey } from '../lib/platform.js'
import type { RpcResult } from '../lib/rpc.js'
import type { ActiveWidget } from '../sdk/types.js'
import type { Theme } from '../theme.js'
import type { ApprovalReq, ClarifyReq, ConfirmReq, DetailsMode, Msg, PanelSection, SecretReq, SectionVisibility, SlashCatalog, SudoReq, VaultCodeReq, VaultSaveLoginReq, VaultUnlockReq } from '../types.js'

import type { RewindSubmission } from './backtrackStore.js'
import type { SubmissionDestination } from './submissionDestination.js'

export interface StateSetter<T> {
  (value: SetStateAction<T>): void
}

export type StatusBarMode = 'bottom' | 'off' | 'top'

export type BatteryCategory = 'bad' | 'critical' | 'dim' | 'good' | 'warn'

// A single battery reading pushed from the Python gateway (`system.battery`).
// `available` is false on machines without a battery; `percent` is 0-100.
export interface BatteryInfo {
  available: boolean
  category: BatteryCategory
  percent: null | number
  plugged: null | boolean
}

export type BusyInputMode = 'interrupt' | 'queue' | 'steer'

export type NoticeLevel = 'error' | 'info' | 'success' | 'warn'

// Credits/usage notice surfaced in the status bar. Shape is snake_case to
// match the gateway WS wire (`notification.show` payload) and the existing
// `Usage` type — no camelCase mapping layer. The `text` already carries its
// own leading glyph (⚠ • ✕ ✓) from the Python policy, so the renderer only
// colours it by `level` and never adds another glyph.
export interface Notice {
  id?: string
  key?: string
  kind?: 'sticky' | 'ttl'
  level?: NoticeLevel
  text: string
  ttl_ms?: null | number
}

// Single source of truth for indicator style names.  Union type is
// derived from this tuple so adding/removing a style only touches one
// line — `useConfigSync` (validation) and `session.ts` (slash arg
// validation + usage hint) both import it.
export const INDICATOR_STYLES = ['ascii', 'emoji', 'kaomoji', 'unicode'] as const
export type IndicatorStyle = (typeof INDICATOR_STYLES)[number]
export const DEFAULT_INDICATOR_STYLE: IndicatorStyle = 'kaomoji'

export interface SelectionApi {
  captureScrolledRows: (firstRow: number, lastRow: number, side: 'above' | 'below') => void
  clearSelection: () => void
  copySelection: () => Promise<string>
  copySelectionNoClear: () => Promise<string>
  getState: () => unknown
  version: () => number
  shiftAnchor: (dRow: number, minRow: number, maxRow: number) => void
  shiftSelection: (dRow: number, minRow: number, maxRow: number) => void
}

export interface CompletionItem {
  display: string
  /** Completion class from the gateway; `skill` is the only kind offered for
   *  an inline `/skill` reference typed mid-message. */
  kind?: string
  meta?: string
  text: string
}

export interface GatewayRpc {
  <T extends RpcResult = RpcResult>(method: string, params?: Record<string, unknown>): Promise<null | T>
}

export interface GatewayServices {
  gw: GatewayClient
  rpc: GatewayRpc
}

export interface GatewayProviderProps {
  children: ReactNode
  value: GatewayServices
}

// ── Billing overlay (Phase 2b: full-modal TUI parity) ────────────────
// The /billing command no longer parses sub-commands; bare `/billing`
// fetches `billing.state` and opens this overlay.  The overlay is a small
// state machine (overview → buy|autoreload|limit → confirm) that performs
// the SAME RPCs as the old slash flows (billing.charge / charge_status /
// auto_reload / step_up).  Backend is unchanged & shared with the CLI.

export type BillingScreen = 'autoreload' | 'buy' | 'confirm' | 'hermes' | 'limit' | 'overview' | 'stepup'

/** Outcome of a charge attempt — lets the overlay route without tearing down. */
export type BillingChargeOutcome =
  | 'submitted' // 202 accepted; settlement is reported via transcript lines
  | 'needs_remote_spending' // insufficient_scope → route to the stepup screen
  | 'error' // any other failure (already surfaced via sys)

/**
 * The functions the overlay needs to talk to the gateway and emit
 * transcript lines.  Built once in `billing.ts` (closing over the live
 * SlashRunCtx) and stashed in the overlay slot, mirroring how a ConfirmReq
 * stashes its `onConfirm` closure.  Keeps all RPC + error-mapping logic in
 * billing.ts (single source of truth) — the overlay only renders + routes.
 */
export interface BillingOverlayCtx {
  /** Run `billing.auto_reload` (enabled/threshold/top_up) → resolve ok/false. */
  applyAutoReload: (enabled: boolean, threshold?: number, topUp?: number) => Promise<boolean>
  /** Run `billing.keep_going_on_credits` (window plans) → resolve ok/false. */
  applyKeepGoingOnCredits: (enabled: boolean) => Promise<boolean>
  /**
   * Submit `billing.charge` for `amount` and poll to settlement. Resolves a
   * discriminated outcome so the overlay can route to the resumable step-up on
   * `needs_remote_spending` instead of tearing down. Settlement/most errors are
   * still reported via transcript lines (the poll is non-blocking).
   */
  charge: (amount: string, idempotencyKey?: string) => Promise<BillingChargeOutcome>
  /**
   * Run the `billing.step_up` device flow (allow Remote Spending). Resolves
   * `true` when the grant lands. The browser opens via the gateway's
   * out-of-band `billing.step_up.verification` event — the overlay just awaits.
   */
  requestRemoteSpending: () => Promise<boolean>
  /** Open the portal in the browser + echo a transcript line. */
  openPortal: (url: string) => void
  /**
   * Re-fetch billing state (`billing.state`) — used by the add-card path's
   * "I've added it — check again" so a card saved on the portal appears without
   * re-running /billing topup. Resolves null on failure (caller keeps the old state).
   */
  refreshState: () => Promise<BillingStateResponse | null>
  /** Emit a transcript system line. */
  sys: (text: string) => void
  /** Validate a custom amount against state bounds + 2dp (mirrors the server). */
  validate: (raw: string) => { amount?: string; error?: string }
}

/** Pending confirm built when leaving the buy/autoreload screen. */
export interface BillingPendingCharge {
  amount: string
  /**
   * Stable idempotency key for THIS purchase, minted when the amount is chosen.
   * Reused across the step-up replay so a re-charge after the grant dedups
   * server-side (and a double-submit collapses to one charge).
   */
  idempotencyKey?: string
}

export interface BillingOverlayState {
  ctx: BillingOverlayCtx
  /** Set when on the 'confirm' screen for a buy. */
  pendingCharge?: BillingPendingCharge | null
  screen: BillingScreen
  state: BillingStateResponse
}

// ── Subscription overlay (in-terminal plan change, V3) ──

// A small state machine: overview → picker → confirm → result, with a stepup
// screen spliced in on demand.
//   overview — plan + status, entry to the picker / resume / manage-on-portal.
//   picker   — the tier catalog (up/down direction hints; current tier shown,
//              not selectable).
//   confirm  — the previewed effect of the chosen change (charge $X now /
//              scheduled at date / no-op / blocked) + the apply action.
//   result   — the outcome, including an SCA/decline upgrade handed off to the
//              portal.
//   stepup   — reached when a mutation returns insufficient_scope: allows remote
//              spending in place, then auto-replays the held action.
export type SubscriptionScreen = 'confirm' | 'overview' | 'picker' | 'result' | 'stepup'

// The action held while the stepup screen allows remote spending, replayed after
// approval: re-preview a tier, re-apply the confirmed pending change, or re-resume.
export type SubscriptionStepUpRetry = { kind: 'apply' } | { kind: 'preview'; tierId: string } | { kind: 'resume' }

/** Outcome of a remote-spending step-up: granted, plus the typed denial (for copy). */
export interface StepUpResult {
  granted: boolean
  error?: string
  message?: string
}

export interface SubscriptionOverlayCtx {
  /**
   * Best-effort card lookup (`billing.state`) for the upgrade confirm — shows
   * WHICH card the upgrade will charge. Resolves null on any failure or when
   * the server doesn't say (older NAS): the confirm keeps its generic line.
   */
  fetchCard: () => Promise<BillingCardInfo | null>
  /**
   * Build {portal}/manage-subscription?org_id=… locally and open it. Resolves
   * ok/false. Pass `tierId` to deep-link a specific plan via `?plan=`.
   */
  openManageLink: (tierId?: string) => Promise<boolean>
  /** Open an arbitrary portal recovery URL (e.g. an upgrade's SCA handoff). */
  openPortal: (url: string) => void
  /** Re-fetch subscription.state. */
  refreshState: () => Promise<SubscriptionStateResponse | null>
  /** POST /preview a change to `tierId` → the chargeless effect quote (or typed error). */
  preview: (tierId: string) => Promise<SubscriptionPreviewResponse | null>
  /** PUT pending-change: schedule a downgrade / same-price change to `tierId`. */
  scheduleChange: (tierId: string) => Promise<BillingMutationResponse | null>
  /** PUT pending-change: schedule a cancellation at period end. */
  scheduleCancellation: () => Promise<BillingMutationResponse | null>
  /** DELETE pending-change: clear a scheduled downgrade / cancellation (resume). */
  resume: () => Promise<BillingMutationResponse | null>
  /** POST /upgrade: charge the card on the subscription + flip the plan now. */
  upgrade: (tierId: string, idempotencyKey?: string) => Promise<SubscriptionUpgradeResponse | null>
  /**
   * Run the `billing.step_up` device flow (allow remote spending / "Remote
   * Spending"). Resolves `{granted}` plus the typed denial (`error`/`message`) so
   * the stepup screen shows the right recovery. The browser opens via the
   * gateway's out-of-band verification event — the stepup screen just awaits.
   */
  requestRemoteSpending: () => Promise<StepUpResult>
  /** Emit a transcript system line. */
  sys: (text: string) => void
}

/** What the confirm screen is about to apply, plus its preview quote. */
export interface SubscriptionPendingChange {
  /** The target tier (null for a cancellation). */
  targetTierId: string | null
  /** How it will be applied — drives which ctx call confirm makes. */
  kind: 'cancellation' | 'tier_change' | 'upgrade'
  /** The preview quote shown on confirm (null = the quote call failed). */
  preview?: null | SubscriptionPreviewResponse
  /**
   * Stable idempotency key for an upgrade charge, minted when confirm opens.
   * Reused on retry so a re-submit dedups server-side.
   */
  idempotencyKey?: string
}

/** The outcome rendered on the result screen. */
export interface SubscriptionResult {
  message: string
  ok: boolean
  /** Set on a successful upgrade; drives the ResultScreen apply-poll. */
  pendingTierId?: null | string
  /** A portal URL to finish an SCA/declined upgrade, when present. */
  recoveryUrl?: null | string
}

export interface SubscriptionOverlayState {
  ctx: SubscriptionOverlayCtx
  /** Set on the 'confirm' screen: the change being confirmed + its preview. */
  pending?: null | SubscriptionPendingChange
  /** Set on the 'result' screen: the outcome to render. */
  result?: null | SubscriptionResult
  screen: SubscriptionScreen
  state: SubscriptionStateResponse
  /** Held while on the 'stepup' screen: the action to replay once the grant lands. */
  stepUpRetry?: null | SubscriptionStepUpRetry
}

export interface ConnectionOverlayState {
  opId: string
}

export interface OverlayState {
  agents: boolean
  agentsInitialHistoryIndex: number
  approval: ApprovalReq | null
  billing: BillingOverlayState | null
  clarify: ClarifyReq | null
  confirm: ConfirmReq | null
  connection: ConnectionOverlayState | null
  connectors: boolean
  /** Ambient widget apps — glanceable dock, non-blocking (never in $isBlocked). */
  ambient: ActiveWidget[]
  /** Modal widget app — owns input, blocks the composer. */
  widget: ActiveWidget | null
  journey: boolean
  mail: boolean
  modelPicker: boolean | { refresh?: boolean }
  pager: null | PagerState
  petPicker: boolean
  pluginsHub: boolean
  rewind: null | RewindOverlay
  secret: null | SecretReq
  vaultCode: null | VaultCodeReq
  vaultSaveLogin: null | VaultSaveLoginReq
  vaultUnlock: null | VaultUnlockReq
  sessions: boolean
  skillsHub: boolean
  subscription: SubscriptionOverlayState | null
  sudo: null | SudoReq
}

/** One earlier user prompt backtrack browsing can return to (`row_id` is its durable message row). */
export interface RewindTarget {
  rowId: number
  text: string
  /** The last stored row before this prompt (a fork keeps rows through it); absent for the first prompt. */
  throughRowId?: number
  turn: number
}

export interface RewindOverlay {
  /** Oldest first, as stored. */
  targets: RewindTarget[]
  /** The session's transcript rows (the `--tui-native` pager draws these). */
  messages?: Msg[]
  /** ↵: put the prompt in the composer and arm a pending edit (nothing is cut yet). */
  onEdit: (target: RewindTarget) => void
  onFork: (target: RewindTarget) => void
  /** Cut back to just before `target` and send `text` (the armed edit's send). */
  onSubmit: (target: RewindTarget, edit: RewindSubmission | string) => void
  onComposerEnter: () => void
  /** A printable key that is not a browse key: browsing closes and the key is typed into the composer. */
  onType: (text: string) => void
  /** Text pasted while browsing: browsing closes and it is pasted into the composer. */
  onPaste: (text: string) => void
}

export interface PagerState {
  lines: string[]
  offset: number
  title?: string
}

export interface TranscriptRow {
  index: number
  key: string
  msg: Msg
}

export interface UiState {
  gatewayConnected?: boolean
  battery: boolean
  batteryStatus: BatteryInfo | null
  bgTasks: Set<string>
  busy: boolean
  busyInputMode: BusyInputMode
  compact: boolean
  // Context compaction in progress (idle/preflight/auto). Distinct from
  // `compact`, which is the /compact layout-density flag.
  compacting: boolean
  destructiveSlashConfirm: boolean
  detailsMode: DetailsMode
  detailsModeCommandOverride: boolean
  // Focus view (/verbose focus) — display-only reduced-output mode. Drives the
  // persistent `◉ focus` status-bar badge; never affects request payloads.
  focusView: boolean
  info: null | SessionInfo
  liveSessionCount: number
  // Instantaneous streaming rate, measured client-side in deltas/s while output
  // arrives (null when idle). Provider streams carry no per-chunk token count,
  // so this is a delta-rate proxy, not tokens; the status bar labels it d/s and
  // prefers it over usage.avg_tps (real tokens/s, but only updates per call).
  liveTps: null | number
  inlineDiffs: boolean
  // `display.inline_images` isn't off: transcript rows draw (and reserve rows for) their images.
  inlineImages: boolean
  mouseTracking: MouseTrackingMode
  notice: Notice | null
  pasteCollapseLines: number
  pasteCollapseChars: number

  sections: SectionVisibility
  sessionTitle: string
  showReasoning: boolean
  indicatorStyle: IndicatorStyle
  sid: null | string
  status: string
  statusBar: StatusBarMode
  // Durable session id (state.db row) of the live session — what session.resume
  // and the exit epilogue take. Kept apart from `info`, which producers replace
  // wholesale with payloads that may omit `stored_session_id`.
  storedSid: null | string
  // display.status_bar.fields — visibility filter for status-rule segments,
  // shared with the classic CLI bar. null = user has not customized (show
  // the default set).
  statusBarFields: null | ReadonlySet<string>
  streaming: boolean
  theme: Theme
  // `display.timestamps` — dim [HH:MM] labels on user/assistant transcript
  // rows, the same config key the classic CLI honors (#41531).
  timestamps: boolean
  usage: Usage
}

export interface VirtualHistoryState {
  bottomSpacer: number
  end: number
  measureRef: (key: string) => (el: unknown) => void
  offsets: ArrayLike<number>
  start: number
  topSpacer: number
}

export interface ComposerPasteResult {
  cursor: number
  /**
   * Re-place this insertion on the composer's live value, which the caller
   * then writes at once; null once the draft it was made for was edited away.
   * `view` is the caller's own value and caret, used to keep the caret.
   */
  land?: (view?: ComposerView) => ComposerPasteResult | null
  value: string
}

export interface ComposerView {
  caret: number
  value: string
}

export type MaybePromise<T> = Promise<T> | T

export interface ComposerActions {
  /** Paste text at the end of the draft as a composer paste would (collapse, path and image detection). */
  appendPaste: (text: string) => Promise<void>
  submitAfterPaste: () => void
  /** Type text at the end of the draft, after any `appendPaste` still resolving. */
  appendText: (text: string) => void
  /** Pull an image off the system clipboard in as a token. */
  attachClipboardImage: () => void
  /** Attach an image by path in as a token. */
  attachImagePath: (path: string) => Promise<void> | void
  /** Attach several images in order to the destination current at the call; stops on any change. */
  attachImagePaths: (paths: readonly string[], options?: { followTyping?: boolean }) => Promise<void>
  clearIn: () => void
  stage?: (text: string, display?: string, destination?: SubmissionDestination, attachments?: QueueItem['attachments']) => QueueItem
  dequeue: (retry?: boolean) => QueueItem | undefined
  enqueue: (text: string, display?: string, destination?: SubmissionDestination, attachments?: QueueItem['attachments']) => QueueItem | void
  handleTextPaste: (event: PasteEvent) => MaybePromise<ComposerPasteResult | null>
  openEditor: () => Promise<void>
  prependQueue: (item: QueueItem, destination?: SubmissionDestination) => void
  pushHistory: (text: string) => void
  /** Put a submitted draft (text with chips + their tokens) back into the same session's empty
   *  composer; false when the session changed or the composer is in use. */
  restoreDraft: (display: string, tokens: readonly ComposerToken[], destination: SubmissionDestination) => boolean
  /** Composer text for queue-edit slot `index` (local items first, then server-queued rows). */
  queueDraft: (index: number) => string
  removeQueue: (index: number) => void
  setCompIdx: StateSetter<number>
  setComposerTokens: StateSetter<ComposerToken[]>
  setHistoryIdx: StateSetter<null | number>
  setInput: StateSetter<string>
  setInputBuf: StateSetter<string[]>
  setQueueEdit: (index: null | number) => void
  takeQueue: (index: number, editedDisplay?: string) => QueueItem | Promise<QueueItem | undefined> | undefined
  /** Reconcile attached payloads against tokens still present in the text. */
  syncTokens: (value: string) => void
  /** Fold an expanded paste back into its chip; returns the composer text after the fold. */
  collapsePaste: (value?: string) => string
  /** Ctrl+P: expand the paste chip at `cursor` / collapse the expanded one. False = nothing to toggle. */
  togglePaste: (cursor: number) => boolean
}

export interface ComposerRefs {
  inputGeneration: MutableRefObject<number>
  deferRestoreSubmit: MutableRefObject<null | ((value: string) => boolean)>
  historyDraftRef: MutableRefObject<string>
  historyRef: MutableRefObject<string[]>
  queueEditRef: MutableRefObject<null | number>
  queueRef: MutableRefObject<QueueItem[]>
  submitRef: MutableRefObject<(value: string) => void>
  tokensRef: MutableRefObject<ComposerToken[]>
}

export interface ComposerState {
  /** The input the held completion rows answer; differs from the typed text while a refresh is in flight. */
  compFor: string
  compIdx: number
  compReplace: number
  completions: CompletionItem[]
  historyIdx: null | number
  input: string
  inputBuf: string[]
  /** A collapsed paste is expanded inline for editing (Ctrl+P folds it back). */
  pasteExpanded: boolean
  queueEditIdx: null | number
  queuedDisplay: string[]
  tokens: ComposerToken[]
}

export interface UseComposerStateOptions {
  gw: GatewayClient
  submitRef: MutableRefObject<(value: string) => void>
  sys: (text: string) => void
}

export interface UseComposerStateResult {
  actions: ComposerActions
  refs: ComposerRefs
  state: ComposerState
}

export interface InputHandlerActions {
  appendMessage: (msg: Msg) => void
  cancelClarify: () => void
  /** User prompts in the transcript on screen (gates the backtrack prime hint). */
  countPrompts: () => number
  die: () => void
  dispatchSubmission: (full: string | QueueItem) => void
  /** Open backtrack browsing (the `/rewind` command, not echoed or counted as typed). */
  openBacktrack: () => void
  guardBusySessionSwitch: (what?: string) => boolean
  newSession: (msg?: string, title?: string) => void
  sys: (text: string) => void
}

export interface InputHandlerContext {
  actions: InputHandlerActions
  composer: {
    actions: ComposerActions
    /** Live TextInput buffer ref, updated synchronously on every keystroke before deferred flushes. */
    liveInputRef?: MutableRefObject<string>
    refs: ComposerRefs
    state: ComposerState
    /** The next-prompt ghost painted in the composer (`paintedPromptSuggestion`), or null. */
    suggestion?: null | string
  }
  gateway: GatewayServices
  terminal: {
    hasSelection: boolean
    scrollRef: RefObject<null | ScrollBoxHandle>
    scrollWithSelection: (delta: number) => void
    selection: SelectionApi
    stdout?: NodeJS.WriteStream
  }
  voice: {
    enabled: boolean
    recordKey: ParsedVoiceRecordKey
    recording: boolean
    setProcessing: StateSetter<boolean>
    setRecording: StateSetter<boolean>
    setVoiceEnabled: StateSetter<boolean>
    setVoiceTts: StateSetter<boolean>
  }
  wheelStep: number
}

export interface InputHandlerResult {
  pagerPageSize: number
}

export interface GatewayEventHandlerContext {
  composer: {
    enqueue?: ComposerActions['enqueue']
    setInput: StateSetter<string>
  }
  gateway: GatewayServices
  session: {
    STARTUP_RESUME_ID: string
    colsRef: MutableRefObject<number>
    newSession: (msg?: string, title?: string) => Promise<unknown> | void
    // Session carried across a transport loss or child exit, cleared after resume.
    recoverSidRef?: MutableRefObject<null | string>
    resetSession: () => void
    resumeById: (id: string) => Promise<void>
    setCatalog: (catalog: null | SlashCatalog) => void
  }
  submission: {
    /** Submit text literally as a prompt — no slash/!/interpolation dispatch.
     *  Used for `-q` startup queries, which are arbitrary launcher-provided
     *  text (parity with one-shot's literal prompt handling). */
    submitLiteralRef: MutableRefObject<(value: string, attachments?: Array<{ path: string; mime: string }>) => void>
    submitRef: MutableRefObject<(value: string) => void>
  }
  system: {
    bellOnComplete: boolean
    bellOnPrompt?: boolean
    stdout?: NodeJS.WriteStream
    sys: (text: string) => void
  }
  transcript: {
    appendMessage: (msg: Msg) => void
    panel: (title: string, sections: PanelSection[]) => void
    setHistoryItems: StateSetter<Msg[]>
  }
  voice: {
    setProcessing: StateSetter<boolean>
    setRecording: StateSetter<boolean>
    setVoiceEnabled: StateSetter<boolean>
    setVoiceTts: StateSetter<boolean>
  }
}

/**
 * What a slash command's composer held at submit time. A skill or alias
 * eventually sends ordinary user text, so the staged image descriptors and the
 * token expander travel with the command instead of dying with the cleared
 * composer.
 */
export interface SlashSubmission {
  attachments: Array<{ path: string; mime: string }>
  expand: (text: string) => string
  /** Puts the images (not the command) back in the composer, for a command that did not use them. */
  restoreImages?: () => void
}

/** `typed` is false for programmatic calls (a picker re-issuing `/model <x>`, the backend's alias
 *  re-dispatch) so shared metrics count each user-typed command once. */
export type SlashHandler = (cmd: string, submission?: SlashSubmission, typed?: boolean) => boolean

export interface SlashHandlerContext {
  composer: {
    attachClipboardImage: () => void
    attachImagePath: (path: string) => Promise<void> | void
    appendPaste: ComposerActions['appendPaste']
    submitAfterPaste: ComposerActions['submitAfterPaste']
    appendText: ComposerActions['appendText']
    attachImagePaths: ComposerActions['attachImagePaths']
    enqueue: ComposerActions['enqueue']
    hasSelection: boolean
    openEditor: () => Promise<void>
    queueRef: MutableRefObject<QueueItem[]>
    restoreDraft?: ComposerActions['restoreDraft']
    selection: SelectionApi
    setInput: StateSetter<string>
  }
  gateway: GatewayServices
  local: {
    catalog: null | SlashCatalog
    getHistoryItems: () => Msg[]
    getLastUserMsg: () => string
    maybeWarn: (value: unknown) => void
    setCatalog: (catalog: null | SlashCatalog) => void
  }
  session: {
    closeSession: (targetSid?: null | string, deferMessages?: boolean) => Promise<unknown>
    die: () => void
    dieWithCode: (code: number) => void
    guardBusySessionSwitch: (what?: string) => boolean
    newLiveSession: (msg?: string, title?: string) => void
    newSession: (msg?: string, title?: string) => Promise<unknown> | void
    resetVisibleHistory: (info?: null | SessionInfo) => void
    resumeById: (id: string) => Promise<void> | void
    setSessionStartedAt: StateSetter<number>
  }
  slashFlightRef: MutableRefObject<number>
  transcript: {
    page: (text: string, title?: string) => void
    panel: (title: string, sections: PanelSection[]) => void
    send: (text: string, showUserMessage?: boolean, displayText?: string, expandOverride?: (value: string) => string,
      submitOpts?: { attachments?: Array<{ path: string; mime: string }> }) => void
    setHistoryItems: StateSetter<Msg[]>
    sys: (text: string) => void
    trimLastExchange: (items: Msg[]) => Msg[]
  }
  voice: {
    setVoiceEnabled: StateSetter<boolean>
    setVoiceRecordKey: (v: ParsedVoiceRecordKey) => void
    setVoiceTts: StateSetter<boolean>
  }
}

export interface AppLayoutActions {
  answerApproval: (choice: string, include?: number[]) => void
  answerApprovalTell: (text: string) => void
  answerClarifyQuestion: (qid: string, answer: string) => void
  answerSecret: (value: string) => void
  answerSudo: (pw: string) => void
  answerVaultCode: (code: string) => void
  answerVaultSaveLogin: (identifier: string, password: string) => void
  answerVaultUnlock: (password: string) => void
  cancelClarify: () => void
  clearSelection: () => void
  activateLiveSession: (id: string) => void
  closeLiveSession: (id: string) => Promise<null | SessionCloseResponse>
  newLiveSession: () => void
  newPromptSession: (prompt: string, modelArg?: string) => void
  onModelSelect: (value: string) => void
  resumeById: (id: string) => void
  setStickyPrompt: (value: string) => void
}

export interface AppLayoutComposerProps {
  cols: number
  compIdx: number
  completions: CompletionItem[]
  empty: boolean
  handleTextPaste: (event: PasteEvent) => MaybePromise<ComposerPasteResult | null>
  input: string
  inputBuf: string[]
  /** Live TextInput buffer ref shared with global key handlers (same-read typing vs Tab/Right). */
  liveInputRef?: MutableRefObject<string>
  pagerPageSize: number
  /** null = no paste chip in the composer; else whether one is expanded for editing. */
  pasteHint: null | 'collapse' | 'expand'
  queueEditIdx: null | number
  queuedDisplay: string[]
  submit: (value: string) => void
  /** The next-prompt ghost to paint in the empty composer, or null. */
  suggestion?: null | string
  updateInput: StateSetter<string>
  voiceRecordKey: ParsedVoiceRecordKey
}

export interface AppLayoutProgressProps {
  showProgressArea: boolean
}

export interface AppLayoutStatusProps {
  cwdLabel: string
  goodVibesTick: number
  lastTurnEndedAt: null | number
  sessionStartedAt: null | number
  sessionTitle: string
  showStickyPrompt: boolean
  statusColor: string
  stickyPrompt: string
  turnStartedAt: null | number
  voiceLabel: string
}

export interface AppLayoutTranscriptProps {
  historyItems: Msg[]
  scrollRef: RefObject<null | ScrollBoxHandle>
  virtualHistory: VirtualHistoryState
  virtualRows: TranscriptRow[]
}

export interface AppLayoutProps {
  actions: AppLayoutActions
  composer: AppLayoutComposerProps
  mouseTracking: MouseTrackingMode
  progress: AppLayoutProgressProps
  status: AppLayoutStatusProps
  transcript: AppLayoutTranscriptProps
}

export interface AppOverlaysProps {
  cols: number
  compIdx: number
  completions: CompletionItem[]
  onApprovalChoice: (choice: string, include?: number[]) => void
  onApprovalTell: (text: string) => void
  /** Text typed while a job suggestion has the keys: it goes to the composer. */
  onApprovalType: (text: string) => void
  onClarifyCancel: () => void
  onClarifyQuestionAnswer: (qid: string, value: string) => void
  onActiveSessionSelect: (sessionId: string) => void
  onActiveSessionClose: (sessionId: string) => Promise<null | SessionCloseResponse>
  onModelSelect: (value: string) => void
  onNewLiveSession: () => void
  onNewPromptSession: (prompt: string, modelArg?: string) => void
  onResumeSelect: (sessionId: string) => void
  onSecretSubmit: (value: string) => void
  onSudoSubmit: (pw: string) => void
  onVaultCodeSubmit: (code: string) => void
  onVaultSaveLoginSubmit: (identifier: string, password: string) => void
  onVaultUnlockSubmit: (password: string) => void
  pagerPageSize: number
}

/**
 * A `[[ … ]]` token sitting in the composer text, plus the payload it stands
 * for. `paste` tokens expand back into their text at submit; `image` tokens
 * are a receipt for a file the gateway already holds, and expand to nothing.
 *
 * `index` is the user-facing number in `[[ Image 2 ]]`; `path` is the gateway
 * path, used to detach the image when its token is deleted.
 */
export type ComposerToken =
  | { index: number; kind: 'image'; label: string; path: string; mime?: string; text?: undefined }
  | { index?: undefined; kind: 'paste'; label: string; path?: string; text: string }
  /** An audio file or video: queued by `media.attach` (standalone gateway), or staged with its `mime` and sent in
   *  prompt.submit `attachments` like an image (session authority). Like an image, expands to nothing. */
  | { index?: undefined; kind: 'media'; label: string; media: 'audio' | 'video'; path: string; mime?: string; text?: undefined }
