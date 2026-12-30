import { agentPageHref } from '@/app/agent-settings/agent-page-route'
import { translateNow } from '@/i18n'
import type { NativeNotificationInput } from '@/store/native-notifications'
import { dismissNotification, type NotificationInput, type NotificationKind, notify } from '@/store/notifications'
import { markPluginReviewsStale, pluginReviewBackendKey, pluginReviewListed } from '@/store/plugin-update-reviews'
import { requestRoute } from '@/store/recovery-requests'

/**
 * Wire shape of a `notification.show` payload — the driver-agnostic
 * `AgentNotice` spine (`agent/credits_tracker.py`) as forwarded by
 * `tui_gateway/server.py`. Snake_case to match the wire.
 *
 * The `text` carries its own leading severity glyph (• ⚠ ✕ ✓) from the Python
 * policy — that's how the CLI/TUI render it (glyph in a status line, no separate
 * icon). The desktop toast is different: every toast renders a kind icon, so we
 * strip the leading glyph and let that icon carry severity (see `stripGlyph`),
 * otherwise the toast shows two markers. The native OS notification keeps the
 * glyph (it has no icon of ours).
 *
 * - `level` is severity: info | warn | error | success.
 * - `kind` is lifetime: `sticky` (stays until an explicit clear) or `ttl`
 *   (self-expires after `ttl_ms`).
 */
export interface AgentNoticePayload {
  text?: string
  level?: string
  kind?: string
  ttl_ms?: null | number
  key?: string
  id?: string
  /** Full text behind a short `text` (the low-disk auto-prune question): the toast's expandable body. */
  detail?: string
  /** On `notification.clear`, what ended (`NotificationClearPayload.scope`): `session` = this session no
   *  longer needs it (it left the Nous route, or a free model suppresses it there); `account` = the account
   *  recovered. Absent (an older gateway): the notice is withdrawn outright. */
  scope?: 'account' | 'session' | null
}

/** Who raised (or withdrew) a notice: `backend` is the (connection, profile) scope key. */
export interface NoticeOwner {
  agent?: { connectionId: string; profile: string }
  backend: string
  sessionId: null | string
}

/** A scoped `notification.clear`: what ended, and whose frame said so. */
export interface NoticeEnding {
  owner: NoticeOwner
  scope: 'account' | 'session'
}

// One toast per notice key is shown account-wide, so it can stand for many owners at once: per key, per
// backend, the sessions whose `notification.show` raised it (a show without a session claims as NO_SESSION).
// The toast is dismissed only when no owner remains. A session clear drops that one session (a session clear
// naming no session drops nothing); an account clear drops every owner of ITS backend, never another
// backend's; a replacement show of the same key only adds its owner. Entries live only while the toast does
// (its onDismiss drops them: a clear, its ttl, the user closing it), so the map stays small.
const NO_SESSION = '\u0000'
const noticeOwners = new Map<string, Map<string, Set<string>>>()

function claimNotice(id: string, owner: NoticeOwner | undefined): void {
  const backends = noticeOwners.get(id) ?? new Map<string, Set<string>>()
  const backend = owner?.backend ?? ''
  const sessions = backends.get(backend) ?? new Set<string>()

  sessions.add(owner?.sessionId || NO_SESSION)
  backends.set(backend, sessions)
  noticeOwners.set(id, backends)
}

/** Drop the claims `ending` withdraws; true when the notice still has an owner. */
function releaseNotice(backends: Map<string, Set<string>>, { owner, scope }: NoticeEnding): boolean {
  if (scope === 'account') {
    backends.delete(owner.backend)
  } else if (owner.sessionId) {
    const sessions = backends.get(owner.backend)

    sessions?.delete(owner.sessionId)

    if (sessions?.size === 0) {
      backends.delete(owner.backend)
    }
  }

  return backends.size > 0
}

/** `credits.window_limit` (agent/credits_tracker.py CREDITS_WINDOW_LIMIT_KEY). */
const WINDOW_LIMIT_KEY = 'credits.window_limit'

/** `credits.window.<gauge id>`: a window plan's 90% heads-up (CREDITS_WINDOW_APPROACH_PREFIX). */
const WINDOW_APPROACH_PREFIX = 'credits.window.'

const LEVEL_TO_TOAST_KIND: Record<string, NotificationKind> = {
  error: 'error',
  info: 'info',
  success: 'success',
  warn: 'warning'
}

// The severity glyphs the Python notice policy prefixes (`•` `⚠` `✕`/`✗` `✓`),
// optionally with a variation selector, plus trailing space. Stripped for the
// desktop toast because the toast already renders a kind icon.
const LEADING_GLYPH = /^[•⚠✕✗✓]\uFE0F?\s*/u

/** Drop a single leading severity glyph so the toast doesn't double up on it. */
export function stripGlyph(text: string): string {
  return text.replace(LEADING_GLYPH, '')
}

/** A `$12.34` money token, as the Nous notice policy formats amounts. */
const MONEY = /\$(\d+(?:\.\d{2})?)/g

/**
 * Used fraction of the cap derived from a "You've used $X of your $Y cap" notice
 * — the first two money tokens are (used, cap). Returns a value in [0, 1], or
 * `null` when the line has no usable pair.
 */
export function usageFraction(text: string | undefined): null | number {
  const amounts = [...(text ?? '').matchAll(MONEY)].map(m => Number(m[1]))

  if (amounts.length < 2 || !(amounts[1] > 0)) {
    return null
  }

  return amounts[0] / amounts[1]
}

/**
 * Accent color for a credit notice, as a range/severity ramp. The usage gauge
 * keys off how much of the cap is spent ($used / $cap): it stays on the toast's
 * default muted color under 75%, then escalates to orange, then red, as the cap
 * nears. `credits.depleted` is red (paused) and `credits.restored` green.
 *
 * Returns a CSS color token or `undefined` (= keep the default muted color).
 * These reuse the app's existing usage palette (`--ui-*`; see the
 * `--context-usage-*` block in styles.css) — no new colors are introduced.
 */
export function noticeAccent(payload: AgentNoticePayload | undefined): string | undefined {
  if (payload?.key === 'credits.depleted') {
    return 'var(--ui-red)'
  }

  if (payload?.key === 'credits.restored') {
    return 'var(--ui-green)'
  }

  // A window plan's 90% heads-up (`credits.window.<id>`, agent/credits_tracker.py): orange, like the
  // credits gauge past 75%.
  if (payload?.key?.startsWith(WINDOW_APPROACH_PREFIX)) {
    return 'var(--ui-orange)'
  }

  const frac = usageFraction(payload?.text)

  if (frac === null) {
    return undefined
  }

  if (frac >= 0.9) {
    return 'var(--ui-red)'
  }

  if (frac >= 0.75) {
    return 'var(--ui-orange)'
  }

  return undefined
}

/**
 * Map an agent notice to a toast input, or `null` when it carries no text.
 *
 * Pure and side-effect free so it can be unit-tested directly. The mapping is
 * the whole contract:
 * - `level` → toast kind (info/warn/error/success, warn→warning).
 * - `sticky` → `durationMs: 0` (persists); `ttl` → `durationMs: ttl_ms`.
 * - the notice `key` doubles as the toast `id`, so re-emitting the same key
 *   REPLACES the prior toast — the credits 50→75→90 line escalates in place
 *   instead of stacking, and a key-matched `notification.clear` can dismiss it.
 */
export function noticeToToast(
  payload: AgentNoticePayload | undefined,
  agent?: NoticeOwner['agent']
): NotificationInput | null {
  const text = payload?.text?.trim()

  // A window plan's limit line is said by the refused turn's error card (same
  // sentence, with Open billing / Retry at reset); a toast would say it twice.
  if (!text || payload?.key === WINDOW_LIMIT_KEY) {
    return null
  }

  const isTtl = payload?.kind === 'ttl'
  const ttl = typeof payload?.ttl_ms === 'number' && payload.ttl_ms > 0 ? payload.ttl_ms : undefined

  // The Python notice text packs a trailing detail after a middot
  // (`… used · $220.00 cap`, `Grant spent · $12.00 top-up left`). On one CLI/TUI
  // status line that reads fine, but the toast follows the title-plus-description
  // convention (Sonner/shadcn): the primary status is the message and the detail
  // drops to a muted second line, instead of inlining a `·` separator.
  // Kept startup warnings are plain lines, including those queued before an upgrade.
  // Only adapt the known cadence template; never run a command or derive a route from its text.
  const review =
    payload?.key?.startsWith('startup-warning.') && !payload.detail
      ? /^(Plugin update for (\S+) needs your review; nothing was changed\.) Run `(hermes plugins update \2)` in a terminal\. \(([\s\S]*)\)$/.exec(
          text
        )
      : null
  const [primary, meta] = splitMeta(review?.[1] ?? stripGlyph(text))

  return {
    // Icon + text tint by usage band (muted → orange → red); undefined keeps
    // the default muted color.
    accentColor: noticeAccent(payload),
    // sticky → 0 (never auto-dismiss); ttl with a ttl_ms → that value; a ttl
    // without a usable ttl_ms falls back to notify()'s per-kind default.
    durationMs: isTtl ? ttl : 0,
    id: payload?.key || payload?.id,
    kind: LEVEL_TO_TOAST_KIND[payload?.level ?? 'info'] ?? 'info',
    message: primary,
    ...(review ? { detail: `${review[4]}\n\n${review[3]}` } : {}),
    ...(review && agent
      ? {
          action: {
            label: translateNow('connectorsPage.dialog.openPlugins'),
            onClick: () => requestRoute(agentPageHref(agent, { kind: 'collection', collection: 'plugins' }))
          }
        }
      : {}),
    meta,
    ...(payload?.detail?.trim() ? { detail: payload.detail.trim() } : {})
  }
}

/**
 * Split a notice line into its primary status and a trailing detail on the first
 * ` · ` (space-middot-space). No middot → the whole line is the primary and
 * there's no meta.
 */
export function splitMeta(text: string): [primary: string, meta: string | undefined] {
  const at = text.indexOf(' · ')

  if (at === -1) {
    return [text, undefined]
  }

  return [text.slice(0, at), text.slice(at + 3) || undefined]
}

// The gateway's one-time lines about an update left to a person (`plugins_cadence._TOLD_ONCE`). The name is read
// only to tell the same news apart from the structured reminder (plugin-update-review-toast.ts), never to act on.
const PLUGIN_UPDATE_NOTICE = /^Plugin update for (\S+) (?:needs your review;|could not be applied automatically\.)/

const pluginUpdateNotices = new Map<string, { key: string; name: string; owner: NoticeOwner }>()

/** The structured reminder covers these plugins of the agent `ownerKey`: withdraw the plain-text toasts it raised for them. */
export function withdrawPluginUpdateNotices(ownerKey: string, names: readonly string[]): void {
  for (const [id, { key, name, owner }] of pluginUpdateNotices) {
    if (pluginReviewBackendKey(owner.backend) === ownerKey && names.includes(name)) {
      pluginUpdateNotices.delete(id)
      clearAgentNotice(key, { owner, scope: 'account' })
    }
  }
}

/** True when the reminder already covers this notice; otherwise the notice is remembered so it can take over. */
function coveredByPluginReviews(payload: AgentNoticePayload | undefined, owner: NoticeOwner | undefined): boolean {
  const key = payload?.key
  const name = key?.startsWith('startup-warning.') ? PLUGIN_UPDATE_NOTICE.exec(payload?.text?.trim() ?? '')?.[1] : null

  if (!key || !name || !owner) {
    return false
  }

  markPluginReviewsStale()

  if (pluginReviewListed(owner.backend, name)) {
    return true
  }

  pluginUpdateNotices.set(JSON.stringify([key, owner.backend]), { key, name, owner })

  return false
}

/** Render a `notification.show` notice as a toast (no-op when it has no text); `owner` is the raising session. */
export function showAgentNotice(payload: AgentNoticePayload | undefined, owner?: NoticeOwner): void {
  const toast = noticeToToast(payload, owner?.agent)

  if (!toast || coveredByPluginReviews(payload, owner)) {
    return
  }

  // Identical queued updates have the same text-derived key across machines, but distinct destinations.
  const id = toast.action && owner ? `${toast.id}:plugins:${owner.backend}` : toast.id

  if (!id) {
    notify(toast)

    return
  }

  claimNotice(id, owner)
  notify({ ...toast, id, onDismiss: () => noticeOwners.delete(id) })
}

/**
 * Withdraw what a `notification.clear` ended (the notice `key` is the toast
 * id). `ending` absent (an older gateway's unscoped clear): dismiss outright.
 * Scoped: drop the claims it names, and dismiss once no owner remains.
 */
export function clearAgentNotice(key: string | undefined, ending?: NoticeEnding): void {
  if (!key || (ending?.scope === 'session' && !ending.owner.sessionId)) {
    return
  }

  if (key.startsWith('startup-warning.')) {
    for (const id of noticeOwners.keys()) {
      if (id.startsWith(`${key}:plugins:`)) {
        withdrawNotice(id, ending)
      }
    }
  }
  withdrawNotice(key, ending)
}

function withdrawNotice(key: string, ending?: NoticeEnding): void {
  const backends = noticeOwners.get(key)

  if (ending && backends && releaseNotice(backends, ending)) {
    return
  }

  noticeOwners.delete(key) // also on the toast's onDismiss; a clear for a toast already gone has no hook to run
  dismissNotification(key)
}

// Only these credit notices are urgent enough to break through as a native OS
// notification (when Hermes is backgrounded): access paused, a window plan's
// limit reached, and access restored. The escalating usage line
// (`credits.usage`) and the grant-spent notice stay in-app toasts only — they
// aren't worth interrupting the user's OS for.
const NATIVE_NOTICE_KEYS = new Set(['credits.depleted', WINDOW_LIMIT_KEY, 'credits.restored'])

/**
 * Map a notice to a native OS notification input, or `null` when it isn't one of
 * the urgent credit notices. Pure — the caller passes the localized `title` and
 * decides whether to dispatch. `global: true` because credit state is
 * account-wide, not tied to a chat session, so it should fire whenever the user
 * is away regardless of which session (if any) is focused. The notice `text`
 * already carries its glyph and is passed through as the raw body.
 */
export function nativeNoticeInput(
  payload: AgentNoticePayload | undefined,
  title: string
): NativeNotificationInput | null {
  const text = payload?.text?.trim()

  if (!text || !payload?.key || !NATIVE_NOTICE_KEYS.has(payload.key)) {
    return null
  }

  return {
    body: text,
    global: true,
    kind: 'credits',
    title
  }
}
