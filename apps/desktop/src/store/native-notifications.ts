import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { browserNotificationsAllowed } from '@/lib/browser-notifications'
import { type HermesOpenTarget, resolveHermesOpenPath } from '@/lib/hermes-open-target'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { normalizeSessionSource } from '@/lib/session-source'
import { persistString, storedString } from '@/lib/storage'

import { recordFeatureToggle } from './desktop-metrics'
import { $gateway } from './gateway'
import { $hapticsMuted } from './haptics'
import { withinNativeNotifyBaseline } from './notify-baseline'
import { allProjectTreeSessions } from './project-tree'
import {
  answerApproval,
  clearApprovalRequest,
  replayPendingApproval,
  sessionApprovalRequest,
  sessionApprovalRequests
} from './prompts'
import { isSessionGone, isSessionGoneForBackgroundPolling, markSessionGone } from './runtime-gone'
import { $activeSessionId, ownerLookupSessionRows, sessionMatchesStoredId } from './session'
import { $focusedStoredSessionId } from './session-focus'
import { storedSessionIdForRuntimeId } from './session-states'
import { onUnseenCompletion } from './session-unread'
import { isBrowserWindow, isSecondaryWindow } from './windows'

export type { HermesOpenTarget }

// Native OS notifications (Electron `Notification`), separate from the in-app
// toast feed in `notifications.ts`. Each kind toggles independently.
export type NativeNotificationKind =
  'approval' | 'backgroundDone' | 'credits' | 'inbox' | 'input' | 'plugin' | 'turnDone' | 'turnError'

export const NATIVE_NOTIFICATION_KINDS: readonly NativeNotificationKind[] = [
  'approval',
  'input',
  'turnDone',
  'turnError',
  'backgroundDone',
  'inbox',
  'credits',
  'plugin'
]

// Blocking prompts — surface even while focused if they're for another session.
const ATTENTION_KINDS = new Set<NativeNotificationKind>(['approval', 'input'])
// Turn completions alert while backgrounded for any interactive Desktop chat
// (active or tracked in this window), while unknown gateway sessions stay quiet.
const TURN_COMPLETION_KINDS = new Set<NativeNotificationKind>(['turnDone', 'turnError'])

// Bounded LRU of runtime session ids interacted with in this Desktop window
// (opened/bound or submitted), so switching tabs/views and alt-tabbing still
// delivers OS completion notifications without letting background bot/cron
// sessions spam the user.
const MAX_TRACKED_DESKTOP_CHAT_SESSIONS = 100
const trackedDesktopChatSessions = new Set<string>()

export function noteDesktopChatSession(sessionId: null | string | undefined): void {
  const normalized = sessionId?.trim()

  if (!normalized) {
    return
  }

  if (trackedDesktopChatSessions.has(normalized)) {
    trackedDesktopChatSessions.delete(normalized)
  }

  trackedDesktopChatSessions.add(normalized)

  while (trackedDesktopChatSessions.size > MAX_TRACKED_DESKTOP_CHAT_SESSIONS) {
    const oldest = trackedDesktopChatSessions.values().next().value

    if (oldest === undefined) {
      break
    }

    trackedDesktopChatSessions.delete(oldest)
  }
}

export function isTrackedDesktopChatSession(sessionId: null | string | undefined): boolean {
  const normalized = sessionId?.trim()

  return Boolean(normalized && trackedDesktopChatSessions.has(normalized))
}

export function __resetTrackedDesktopChatSessionsForTests(): void {
  trackedDesktopChatSessions.clear()
}

export interface NativeNotificationPrefs {
  enabled: boolean
  kinds: Record<NativeNotificationKind, boolean>
}

const STORAGE_KEY = 'hermes:native-notifications'

const DEFAULT_PREFS: NativeNotificationPrefs = {
  enabled: true,
  kinds: {
    approval: true,
    backgroundDone: true,
    credits: true,
    inbox: true,
    input: true,
    plugin: true,
    turnDone: true,
    turnError: true
  }
}

function readPrefs(): NativeNotificationPrefs {
  const raw = storedString(STORAGE_KEY)

  if (!raw) {
    return DEFAULT_PREFS
  }

  try {
    const parsed = JSON.parse(raw) as Partial<NativeNotificationPrefs>
    const kinds = { ...DEFAULT_PREFS.kinds }

    for (const kind of NATIVE_NOTIFICATION_KINDS) {
      const value = parsed.kinds?.[kind]

      if (typeof value === 'boolean') {
        kinds[kind] = value
      }
    }

    return {
      enabled: typeof parsed.enabled === 'boolean' ? parsed.enabled : DEFAULT_PREFS.enabled,
      kinds
    }
  } catch {
    return DEFAULT_PREFS
  }
}

export const $nativeNotifyPrefs = atom<NativeNotificationPrefs>(readPrefs())

function writePrefs(next: NativeNotificationPrefs) {
  $nativeNotifyPrefs.set(next)
  persistString(STORAGE_KEY, JSON.stringify(next))
}

export function setNativeNotifyEnabled(enabled: boolean) {
  recordFeatureToggle('native_notifications', $nativeNotifyPrefs.get().enabled, enabled)
  writePrefs({ ...$nativeNotifyPrefs.get(), enabled })
}

export function setNativeNotifyKind(kind: NativeNotificationKind, on: boolean) {
  const prev = $nativeNotifyPrefs.get()
  recordFeatureToggle('notification_kind', prev.kinds[kind], on)
  writePrefs({ ...prev, kinds: { ...prev.kinds, [kind]: on } })
}

// De-dupe replayed events for the same kind+session. Self-evicting: entries
// older than the window are pruned on every dispatch, so the map can't grow.
const THROTTLE_MS = 1000
const lastFiredAt = new Map<string, number>()

function throttled(key: string, now: number): boolean {
  for (const [k, at] of lastFiredAt) {
    if (now - at >= THROTTLE_MS) {
      lastFiredAt.delete(k)
    }
  }

  if (lastFiredAt.has(key)) {
    return true
  }

  lastFiredAt.set(key, now)

  return false
}

// "Backgrounded" = the user isn't on Hermes. `document.hidden` only flips when
// minimized/occluded; an alt-tabbed window is visible-but-unfocused, so we also
// check `document.hasFocus()`.
function isBackgrounded(): boolean {
  if (typeof document === 'undefined') {
    return false
  }

  if (document.hidden) {
    return true
  }

  return typeof document.hasFocus === 'function' && !document.hasFocus()
}

function shouldFire(kind: NativeNotificationKind, sessionId?: null | string, global = false, unseen = false): boolean {
  // Global notifications aren't tied to a chat session (e.g. pet generation,
  // which runs from the command center with no active conversation). They fire
  // whenever the user is away, with no session-match requirement — otherwise a
  // background run started without an open session would be silently dropped.
  if (global) {
    return isBackgrounded()
  }

  // A chat finished out of view (its unread dot just lit): alert even while Hermes is focused on
  // another chat. The active chat behind an unfocused window keeps the turn-complete alert below.
  if (unseen) {
    return !(isBackgrounded() && Boolean(sessionId) && sessionId === $activeSessionId.get())
  }

  // Attention kinds break through for an off-screen session even while focused.
  if (ATTENTION_KINDS.has(kind)) {
    return isBackgrounded() || (Boolean(sessionId) && sessionId !== $activeSessionId.get())
  }

  // Turn completions for interactive Desktop chats (on screen or tracked in this
  // window) alert while backgrounded; unknown gateway sessions (messaging,
  // kanban, cron) remain suppressed so they can't spam a toast per bot run.
  if (TURN_COMPLETION_KINDS.has(kind)) {
    return isBackgrounded() && Boolean(sessionId) && (isOnScreen(sessionId) || isTrackedDesktopChatSession(sessionId))
  }

  // Other completion kinds: only the session on screen, only while away — so a busy
  // gateway (messaging, kanban, cron) can't spam a toast per background session.
  return isBackgrounded() && Boolean(sessionId) && isOnScreen(sessionId)
}

/** The session the user last had in front of them: the primary pane's chat, or the chat in the
 *  focused session tile (whose runtime id is never `$activeSessionId`). */
function isOnScreen(sessionId: null | string | undefined): boolean {
  if (!sessionId) {
    return false
  }

  if (sessionId === $activeSessionId.get()) {
    return true
  }

  const focusedStoredId = $focusedStoredSessionId.get()

  return focusedStoredId !== null && storedSessionIdForRuntimeId(sessionId) === focusedStoredId
}

/** Last-resort label for a session the renderer has no row for (yet): the id
 *  tail still tells three parked approvals apart. */
const shortSessionId = (id: string) => `#${id.slice(-6)}`

/** Blocking prompts name their session in the title ("Approval needed — Fix the
 *  flaky test") so parallel parked approvals stay tellable apart; the caller's
 *  `title` stays the bare fallback for a prompt with no session. */
const NAMED_TITLE_KEYS: Partial<Record<NativeNotificationKind, string>> = {
  approval: 'notifications.native.approvalTitleNamed',
  input: 'notifications.native.inputTitleNamed'
}

/** Sidebar naming order (title → preview → short id), truncated for OS notification titles. */
function sessionLabel(runtimeSessionId: string, storedSessionId?: string): string {
  const storedId = storedSessionIdForRuntimeId(runtimeSessionId) ?? storedSessionId ?? runtimeSessionId
  // A chat held only in a project's tree (a preview, the shelf or a lane not paged into recents) has
  // no row in the recents slices.
  const row =
    ownerLookupSessionRows().find(session => sessionMatchesStoredId(session, storedId)) ??
    allProjectTreeSessions().find(session => sessionMatchesStoredId(session, storedId))
  const name = row?.title?.trim() || row?.preview?.trim() || shortSessionId(storedId)

  return name.length > 80 ? `${name.slice(0, 80).trimEnd()}…` : name
}

/** Sidebar naming order (title → preview → short id) via the locale's
 *  named-title template; the runtime id the caller already passes is the whole
 *  hint needed. */
function withSessionLabel(namedKey: string, runtimeSessionId: string): string {
  return translateNow(namedKey, sessionLabel(runtimeSessionId))
}

export interface NativeNotificationAction {
  id: string
  text: string
  /** Serializable activate target echoed back on button press (plugin path). */
  activate?: string
}

export interface NativeNotificationInput {
  kind: NativeNotificationKind
  title: string
  /** Named-title template (session name appended) overriding the kind's default. */
  namedTitleKey?: string
  body?: string
  sessionId?: null | string
  /**
   * Not tied to a chat session (e.g. pet generation). Fires whenever the user
   * is away, bypassing the session-match gate that completion kinds normally
   * require.
   */
  global?: boolean
  /** The chat finished while the user was looking elsewhere (its unread dot lit): fires even while
   *  Hermes is focused on another chat. */
  unseen?: boolean
  /** The chat's stored id, for click-to-focus and its name when the runtime id has no live binding
   *  (a settle parked across a reconnect, whose runtime was dropped). */
  storedSessionId?: string
  silent?: boolean
  actions?: NativeNotificationAction[]
  /**
   * Extra throttle/dedupe discriminator for session-less notifications (e.g.
   * the plugin id), so unrelated emitters of the same kind don't collapse
   * into one another. Never drives click-to-focus like `sessionId` does.
   */
  tag?: string
  /** Absolute file path for the OS notification icon (Electron). */
  icon?: string
  /**
   * Resolved hash-router path to open on body click when there is no
   * `sessionId` (plugins). Same vocabulary as `hermes://index-network/intent/1`.
   */
  activate?: string
  /** Renderer-side handle so click/action can invoke registered callbacks. */
  notifyId?: string
}

/** Every guard dispatch applies before its throttle: the preference and kind, the post-connect quiet
 *  interval and the focus/active-session condition. Reads only, so it can be asked ahead of time. */
function nativeNotificationPasses({
  global,
  kind,
  sessionId,
  unseen
}: Pick<NativeNotificationInput, 'global' | 'kind' | 'sessionId' | 'unseen'>) {
  const prefs = $nativeNotifyPrefs.get()

  return (
    prefs.enabled && prefs.kinds[kind] && !withinNativeNotifyBaseline() && shouldFire(kind, sessionId, global, unseen)
  )
}

// Main's answer to whether it can show an OS notification, asked once per window (bridge); false
// until it arrives.
const hostNotifySupport = new WeakMap<NonNullable<Window['hermesDesktop']>, { known: Promise<void>; supported: boolean }>()

/** Ask main, once per window, whether it can show OS notifications. Resolves when the answer is in
 *  (never rejects); undefined where there is nothing to ask (no bridge, or a browser, which checks
 *  its permission live). */
export function readHostNotifySupport(): Promise<void> | undefined {
  const bridge = window.hermesDesktop

  if (!bridge?.notify || isBrowserHostedDesktop()) {
    return undefined
  }

  let entry = hostNotifySupport.get(bridge)

  if (!entry) {
    const created = { known: Promise.resolve(), supported: false }
    created.known = (bridge.notifySupported?.() ?? Promise.resolve(false)).then(
      supported => void (created.supported = supported === true),
      () => undefined
    )
    hostNotifySupport.set(bridge, (entry = created))
  }

  return entry.known
}

/** Whether the host could show a notification handed to it now. Not known yet counts as no. */
function hostCanNotify(): boolean {
  const bridge = window.hermesDesktop

  if (!bridge?.notify) {
    return false
  }

  if (isBrowserHostedDesktop()) {
    return browserNotificationsAllowed()
  }

  void readHostNotifySupport()

  return hostNotifySupport.get(bridge)?.supported === true
}

/** Whether this host could show a background `turnDone` OS notification right now, independent of
 *  which session is currently on screen (used for PC-wide connection-level presence). */
export function turnDoneHostCanAlert(): boolean {
  const prefs = $nativeNotifyPrefs.get()

  return prefs.enabled && prefs.kinds.turnDone && !withinNativeNotifyBaseline() && hostCanNotify()
}

/** Whether this client's turn-done notification for `sessionId` passes every guard dispatch applies
 *  before handing it to the host, and the host could show it: in a browser the live permission the
 *  browser bridge checks, on Desktop main's OS notification support. The dispatch throttle is not
 *  predicted (asking must not spend it), nor whether the OS then displays it. */
export function turnDoneNotificationWouldFire(sessionId: string): boolean {
  return nativeNotificationPasses({ kind: 'turnDone', sessionId }) && hostCanNotify()
}

/** Returns true when the notification passed every guard and was handed to the
 *  OS bridge — callers registering per-notification state (plugin handlers)
 *  must only do so on true, or suppressed/throttled notifications leak it. */
export function dispatchNativeNotification(input: NativeNotificationInput): boolean {
  if (!nativeNotificationPasses(input)) {
    return false
  }

  if (throttled(`${input.kind}:${input.sessionId ?? input.tag ?? (input.global ? 'global' : '')}`, Date.now())) {
    return false
  }

  const namedKey = input.sessionId ? (input.namedTitleKey ?? NAMED_TITLE_KEYS[input.kind]) : undefined
  const title =
    namedKey && input.sessionId
      ? withSessionLabel(namedKey, input.sessionId)
      : input.sessionId && TURN_COMPLETION_KINDS.has(input.kind) && input.sessionId !== $activeSessionId.get()
        ? `${input.title} — ${sessionLabel(input.sessionId, input.storedSessionId)}`
        : input.title

  void window.hermesDesktop?.notify({
    actions: input.actions,
    activate: input.activate,
    body: input.body,
    focusSessionId: (input.sessionId ? storedSessionIdForRuntimeId(input.sessionId) : null) ?? input.storedSessionId,
    icon: input.icon,
    kind: input.kind,
    notifyId: input.notifyId,
    sessionId: input.sessionId ?? undefined,
    // The app-sounds mute also silences OS notification sounds.
    silent: $hapticsMuted.get() || input.silent,
    tag: input.tag,
    title
  })

  return true
}

// A chat that finishes while the user looks elsewhere lights its sidebar unread dot; alert at the same
// edge, which already skips the focused chat and messaging conversations. Only the window that keeps
// the sidebar alerts: a single-chat or browser pop-out has no dot to match.
if (!isSecondaryWindow() && !isBrowserWindow()) {
  onUnseenCompletion(({ failed, runtimeId, source, storedSessionId }) => {
    // Cron runs keep their unread dot (the cron list is part of unread) but are the gateway's own
    // scheduled work, not a chat the user is waiting on: no alert per run.
    if (normalizeSessionSource(source) === 'cron') {
      return
    }

    const sessionId = runtimeId ?? storedSessionId

    // No body: the title already names the chat, as it does for any turn-complete alert for a chat
    // that isn't the active one.
    dispatchNativeNotification({
      // A turn that ended on an error says so, and follows the Turn failed switch instead of Response ready.
      kind: failed ? 'turnError' : 'turnDone',
      sessionId,
      storedSessionId,
      title: translateNow(failed ? 'notifications.native.turnErrorTitle' : 'notifications.native.turnDoneTitle'),
      unseen: true
    })
  })
}

// -- the plugin door (`ctx.os.notify`) ----------------------------------------

export interface PluginNotificationAction {
  id: string
  label: string
  /** Navigate here on button press (path or `hermes://index-network/intent/1`). */
  activate?: HermesOpenTarget
  /** Renderer callback — only `id` crosses IPC; this stays in-process. */
  onAction?: () => void
}

export interface PluginNativeNotificationInput {
  title: string
  body?: string
  silent?: boolean
  /** Absolute filesystem path for the notification icon. */
  icon?: string
  /**
   * Where body-click should land. Accepts a plugin deep link
   * (`hermes://index-network/intent/1`), a hash path (`/index-network/intent/1`),
   * or `{ path, params }` — all resolve through the same helper as OS deep links.
   */
  activate?: HermesOpenTarget
  /** Extra work on body click (runs in addition to `activate` navigation). */
  onActivate?: () => void
  actions?: PluginNotificationAction[]
}

interface PendingPluginNotify {
  onActivate?: () => void
  actions: Map<string, () => void>
}

const pendingPluginNotify = new Map<string, PendingPluginNotify>()

function mintNotifyId(pluginId: string): string {
  return `${pluginId}:${Date.now().toString(36)}:${Math.random().toString(36).slice(2, 8)}`
}

/** Invoke body-click callback if one was registered for this notify id. */
export function invokePluginNotifyActivate(notifyId: string | undefined): void {
  if (!notifyId) {
    return
  }

  const pending = pendingPluginNotify.get(notifyId)
  pending?.onActivate?.()
}

/** Invoke an action-button callback. Returns true when a handler ran. */
export function invokePluginNotifyAction(notifyId: string | undefined, actionId: string | undefined): boolean {
  if (!notifyId || !actionId) {
    return false
  }

  const handler = pendingPluginNotify.get(notifyId)?.actions.get(actionId)

  if (!handler) {
    return false
  }

  handler()

  return true
}

/** Drop pending handlers (tests / after a click consumed the toast). */
export function clearPluginNotifyHandlers(notifyId?: string): void {
  if (notifyId) {
    pendingPluginNotify.delete(notifyId)

    return
  }

  pendingPluginNotify.clear()
}

/** Native OS notification on behalf of a plugin. One "Plugin notifications"
 *  preference gates all plugins; the plugin id keys throttling/dedupe so two
 *  plugins can't collapse each other's notifications. Fires only while the
 *  user is away from Hermes — the in-app toast (`host.notify`) covers the
 *  foreground case. */
export function dispatchPluginNativeNotification(pluginId: string, input: PluginNativeNotificationInput): void {
  const activate = resolveHermesOpenPath(input.activate) ?? undefined
  const notifyId = input.onActivate || input.actions?.some(a => a.onAction) ? mintNotifyId(pluginId) : undefined

  const actions: NativeNotificationAction[] | undefined = input.actions?.map(action => ({
    activate: resolveHermesOpenPath(action.activate) ?? undefined,
    id: action.id,
    text: action.label
  }))

  const fired = dispatchNativeNotification({
    actions,
    activate,
    body: input.body,
    global: true,
    icon: input.icon,
    kind: 'plugin',
    notifyId,
    // The app-sounds mute also silences OS notification sounds.
    silent: $hapticsMuted.get() || input.silent,
    tag: pluginId,
    title: input.title
  })

  // Register renderer callbacks only for notifications that actually reached
  // the OS — a throttled/suppressed one can never be clicked, so registering
  // first would leak the closures for the window's lifetime.
  if (fired && notifyId) {
    const handlers = new Map<string, () => void>()

    for (const action of input.actions ?? []) {
      if (action.onAction) {
        handlers.set(action.id, action.onAction)
      }
    }

    pendingPluginNotify.set(notifyId, { actions: handlers, onActivate: input.onActivate })
  }
}

// Resolve a pending approval from a notification button, mirroring the in-app
// Run/Reject bar. Keyed by session id — a background approval has no local guard.
export async function respondToApprovalAction(sessionId: null | string, actionId: string): Promise<void> {
  const [action, ...idParts] = actionId.split(':')
  const requestId = idParts.length ? idParts.join(':') : sessionApprovalRequest(sessionId).get()?.requestId
  const choice = action === 'approve' ? 'once' : action === 'reject' ? 'deny' : null

  if (!choice) {
    return
  }

  if (sessionId && isSessionGone(sessionId)) {
    return
  }

  const gateway = $gateway.get()

  if (!gateway) {
    return
  }

  try {
    const parked = sessionApprovalRequests(sessionId)
      .get()
      .find(request => request.requestId === requestId)

    await answerApproval(gateway, parked ?? { sessionId, requestId }, choice)

    if (requestId || sessionApprovalRequest(sessionId).get()?.requestId === undefined) {
      clearApprovalRequest(sessionId, requestId)
    }

    void replayPendingApproval(gateway, sessionId).catch(() => undefined)
  } catch (error) {
    if (sessionId && isSessionGoneForBackgroundPolling(error)) {
      markSessionGone(sessionId)
    }

    // Leave the prompt parked so the user can still resolve it in-app.
  }
}

// Settings "send test" — bypasses gating. Returns whether the OS accepted it so
// the panel can flag a silent permission failure instead of looking dead.
export async function sendTestNativeNotification(title: string, body: string): Promise<boolean> {
  const bridge = window.hermesDesktop

  if (!bridge?.notify) {
    return false
  }

  try {
    return await bridge.notify({ body, kind: 'turnDone', title })
  } catch {
    return false
  }
}
