import type { Unstable_TriggerItem } from '@assistant-ui/core'
import type { ConnectionState } from '@hermes/shared'

import type { SlashChipKind } from '@/components/assistant-ui/directive-text'
import { desktopSlashCommandPicksArgument } from '@/lib/desktop-slash-commands'
import type { ComposerAttachment } from '@/store/composer'
import { setSessionPickerOpen } from '@/store/session'

import { composerPlainText } from './rich-editor'
import type { TriggerState } from './text-utils'

export const COMPOSER_STACK_BREAKPOINT_PX = 320

// Above the stack breakpoint but still cramped: the model pill sheds its label
// for its chevron icon so the controls stop crowding the input before the whole
// row has to stack. Progressive collapse: full pill → icon pill → stacked.
//
// Sized off what the controls actually cost, because guessing put the two
// stages on top of each other. With the full pill the controls take ~284px
// (pill 111 + the icon cluster), so at the old 440 the inline input was ~156px
// — barely over its 128px minimum. A few words wrapped, wrapping is what
// stacks the row, and the pill's chevron arrived at the same moment the row
// gave up, which is the one thing progressive collapse is supposed to avoid.
// At 560 the label goes while the input still has ~276px, and the ~110px the
// chevron frees is spent keeping the row single for another stretch.
export const COMPOSER_COMPACT_PILL_PX = 560

// The ladder keeps going below the stack breakpoint — a pane can be far
// narrower than even the stacked controls row. Both rungs are budgeted
// against that row's real cost: menu ~24 + surface padding 16 + the cluster
// (~190; ~218 mid-turn with the queue button).
//
// At 260 the three voice toggles fold into the one menu HUD mode already
// uses, clearing the mid-turn worst case with margin. Each stage sits clear
// of the floor below it rather than arriving the instant the previous one
// gives out — the mistake COMPOSER_COMPACT_PILL_PX documents.
export const COMPOSER_FOLD_VOICE_PX = 260

// Type and send, nothing else. A pane can be dragged to MIN_PANE_PX (80), and
// even with voice folded the row still costs ~150, so the last rung drops the
// pill AND the voice menu. Both stay reachable — the model by hotkey and the
// full picker, dictation from any wider pane — and Send fits with room to
// spare for compact desktop targets (~74 all-in). useComposerMetrics budgets
// larger touch tokens separately and puts menu/Send on separate rows below
// the two-target floor, retaining their 44px hit areas.
export const COMPOSER_MINIMAL_PX = 180

// A single editor line is ~28px (--composer-input-min-height 1.625rem + 0.5rem
// vertical padding). Anything taller means the text wrapped to a second line,
// which is when the composer should expand to the stacked layout.
export const COMPOSER_SINGLE_LINE_MAX_PX = 36

export const COMPOSER_FADE_BACKGROUND =
  'linear-gradient(to bottom, transparent, color-mix(in srgb, var(--dt-background) 10%, transparent))'

// Quiet period after the last keystroke before persisting the draft;
// unmount/pagehide flushes bypass it.
export const DRAFT_PERSIST_DEBOUNCE_MS = 400

/**
 * Keep a reconnecting draft editable so transient gateway dials cannot blur
 * the editor and discard the user's caret. Submission still reads the
 * independent `disabled` prop, so non-open states cannot send.
 *
 * An `open` state paired with `disabled=true` is a transient disagreement
 * between the connection atoms; fail closed until they converge.
 */
export function shouldDisableComposerInput(disabled: boolean, gatewayState: ConnectionState): boolean {
  return disabled && gatewayState === 'open'
}

export const pickPlaceholder = (pool: readonly string[]) => pool[Math.floor(Math.random() * pool.length)]

/**
 * Width classes for the unstacked vs stacked composer editor.
 *
 * The inline (unstacked) editor lives in a CSS-grid `1fr` column — not a flex
 * row — so `flex-1` never grows it. Pairing that with
 * `--composer-input-inline-min-width` (8rem) pinned the field to the ~129pt
 * sliver measured in #99728 while mid-run controls kept their intrinsic width.
 * `w-full min-w-0` fills the grid track and lets the column shrink cleanly.
 */
export function composerInputWidthClass(stacked: boolean): string {
  return stacked ? 'w-full' : 'w-full min-w-0'
}

/** Completion items can carry an `action` (set in use-slash-completions) that
 *  runs a side effect on pick instead of inserting a chip — e.g. the session
 *  picker's "Browse all…" entry opens the overlay. Table-driven so new action
 *  items are a registry row, not a composer branch. */
export const COMPLETION_ACTIONS: Record<string, () => void> = {
  'session-picker': () => setSessionPickerOpen(true)
}

/** Map a picked `/` completion to its pill accent. Driven by the completion
 *  group set in use-slash-completions (Skills / Themes / Commands|Options). */
export function slashChipKindForItem(item: Unstable_TriggerItem): SlashChipKind {
  const group = (item.metadata as { group?: unknown } | undefined)?.group

  if (group === 'Skills') {
    return 'skill'
  }

  if (group === 'Themes') {
    return 'theme'
  }

  return 'command'
}

/** True for a skill completion — the only kind offered mid-message. */
export const isSkillItem = (item: Unstable_TriggerItem) => slashChipKindForItem(item) === 'skill'

/** A `/` query is at its arg stage once it's past the command name. */
export const slashArgStage = (query: string) => /\s/.test(query)

/** Empty slash-argument results are never a reason to mount the popover. */
export const isEmptySlashArgumentStage = (trigger: TriggerState | null, hasItems: boolean) =>
  trigger?.kind === '/' && slashArgStage(trigger.query) && !hasItems

/** The `/command` token of a slash query (`personality x` → `/personality`). */
export const slashCommandToken = (query: string) => `/${query.split(/\s+/, 1)[0]?.toLowerCase() ?? ''}`

/** The slash menu closes at the first whitespace after the command name. Only a
 *  command whose argument is picked from a list keeps it, until a second space
 *  or a line break. */
export const slashMenuFinished = (query: string) =>
  slashArgStage(query) && (/\n|\s{2}/.test(query) || !desktopSlashCommandPicksArgument(slashCommandToken(query)))

/** Typed `/` query or completion text without the leading slash. */
export const slashCompletionToken = (value: string) => value.replace(/^\//, '').trimEnd().toLowerCase()

/**
 * Which row Space/Enter should take. Tab always uses the highlight; this is
 * the "still suggesting, don't steal what I typed" pick.
 *
 * `/com` + a highlighted `/compress` still completes. `/review` while
 * `/compress` is the leftover highlight does not. An exact list match wins
 * so a fully typed command isn't replaced by a longer/fuzzier neighbour.
 */
export function implicitSlashAcceptIndex(
  query: string,
  itemTexts: readonly string[],
  activeIndex: number,
  activeExplicit: boolean
): number | null {
  // A deliberately arrowed or pointed-at highlight ALWAYS wins — "Enter means I want this
  // one", even on a bare `/` query where no command name has been typed yet.
  // This must be checked before the `!typed` early-return so an explicit pick
  // is never suppressed on a bare `/` (#98535).
  if (activeExplicit && itemTexts[activeIndex] != null) {
    return activeIndex
  }

  const typed = slashCompletionToken(query)

  if (!typed) {
    return null
  }

  const exact = itemTexts.findIndex(text => slashCompletionToken(text) === typed)

  if (exact >= 0) {
    return exact
  }

  const active = itemTexts[activeIndex]

  if (active != null && slashCompletionToken(active).startsWith(typed)) {
    return activeIndex
  }

  const prefixHits = itemTexts.flatMap((text, index) => (slashCompletionToken(text).startsWith(typed) ? [index] : []))

  return prefixHits.length === 1 ? prefixHits[0] : null
}

/** What a completion row IS, independent of where it sits: the adapter ids
 *  carry a `|index` suffix, so they change whenever the list re-sorts. */
function triggerItemIdentity(item: Unstable_TriggerItem | undefined): null | string {
  if (!item) {
    return null
  }

  const meta = item.metadata as { command?: string; rawText?: string } | undefined

  return `${item.type}:${meta?.rawText || meta?.command || item.label}`
}

/**
 * Where the highlight goes when the completion list is replaced under it (a
 * slower source finishing, a background refresh). Kept by index, Enter or Tab
 * in the "/" menu ran a command the user had not chosen.
 *
 * A row the user arrowed or pointed to is followed to its new position by identity; if
 * the new list no longer offers it, the pick is dropped back to a suggestion
 * on row 0, never silently moved to whatever neighbour now holds its index.
 * The default highlight is only a suggestion, so it just stays in range.
 */
export function followTriggerPick(
  previous: readonly Unstable_TriggerItem[],
  next: readonly Unstable_TriggerItem[],
  activeIndex: number,
  activeExplicit: boolean
): { activeExplicit: boolean; activeIndex: number } {
  if (!activeExplicit) {
    return { activeExplicit, activeIndex: Math.min(activeIndex, Math.max(0, next.length - 1)) }
  }

  const picked = triggerItemIdentity(previous[activeIndex])
  const index = picked === null ? -1 : next.findIndex(item => triggerItemIdentity(item) === picked)

  return index >= 0 ? { activeExplicit: true, activeIndex: index } : { activeExplicit: false, activeIndex: 0 }
}

export interface TriggerAcceptInput {
  /** The user moved the highlight themselves (arrow keys or the pointer) rather than
   *  inheriting the list's default first row. */
  activeExplicit: boolean
  /** The trigger is a slash command whose argument is arbitrary prose. */
  freeTextArgStage: boolean
  key: string
  kind: TriggerState['kind']
  query: string
  /** Shift is held: the keystroke belongs to the editor (Shift+Enter newline, Shift+Space space). */
  shiftKey?: boolean
}

/**
 * Whether a keypress accepts the highlighted completion while the popover is
 * open. Tab is always an accept — it has no other meaning in the composer.
 *
 * Enter and Space are conditional, because both mean something else while a
 * free-text argument is being written (`/goal ship the redesign`). Space types
 * a space, and Enter sends the message; letting either take the popover's
 * pre-highlighted row would swap the prose the user is mid-sentence on for a
 * subcommand they never chose. Enter still accepts once the user has arrowed
 * to a row deliberately, so the highlight never lies about what Enter will do.
 * Shifted Enter/Space (newline, literal space) always belong to the editor.
 */
export function acceptsTriggerCompletion({
  activeExplicit,
  freeTextArgStage,
  key,
  kind,
  query,
  shiftKey = false
}: TriggerAcceptInput): boolean {
  if (key === 'Tab') {
    return true
  }

  // Shift+Enter is the composer's newline and Shift+Space a literal space: the
  // editor must get them, never the highlighted row, even when the user has
  // arrowed to it or is past a free-text argument.
  if (shiftKey) {
    return false
  }

  if (key === 'Enter') {
    return !freeTextArgStage || activeExplicit
  }

  // Space is slash-only (an `@` mention takes a literal space) and gated to a
  // non-empty query so a bare `/ ` still types a space. A second space in a row
  // dismisses the list, so it must not pick the highlighted row.
  return key === ' ' && kind === '/' && /\S$/.test(query) && !freeTextArgStage
}

export interface QueueEditState {
  attachments: ComposerAttachment[]
  draft: string
  entryId: string
  sessionKey: string
}

export const cloneAttachments = (attachments: ComposerAttachment[]) => attachments.map(a => ({ ...a }))

export interface PendingDraftPersist {
  scope: string | null
  text: string
}

/**
 * Defense-in-depth for #54527: the debounce timer and the `pagehide` flush
 * both write a captured `{ scope, text }` pair some time after it was
 * scheduled. Before either commits the write, this checks the pair is still
 * the one currently on file — i.e. nothing cleared or replaced it in the
 * meantime (a session swap, a newer keystroke). The scope-capture fix
 * upstream (`draftScopeRef`) already makes every captured pair correct by
 * construction; this guard exists so that if a future change reintroduces a
 * stale/live-ref read at one of these call sites, the write is dropped
 * instead of silently filing one session's text under another session's key.
 */
export function isPendingDraftPersistCurrent(
  pending: PendingDraftPersist | null,
  expected: PendingDraftPersist | null
): boolean {
  return pending !== null && expected !== null && pending.scope === expected.scope && pending.text === expected.text
}

/**
 * The composer text a keystroke should decide from.
 *
 * `mirror` (the composer's draftRef) is refreshed by a coalesced per-frame
 * flush, so within a frame of a keystroke or paste it still holds the previous
 * text. A decision that can act on the draft — the sent-message recall guard
 * replaces the composer — has to read the live editor instead.
 */
export function liveComposerDraft(editor: HTMLElement | null | undefined, mirror: string): string {
  return editor ? composerPlainText(editor) : mirror
}

/** The Portal/Classic surface split (body, input a11y label, classic-only dictation banner).
 *  `portal` is the simplified composer, not the HUD. */
export function composerSurfaceMode(
  redesigned: boolean,
  hudMode: boolean,
  labels: { classic: string; hermes: string }
): { label: string; portal: boolean; showClassicVoiceActivity: boolean } {
  if (redesigned && !hudMode) {
    return { label: labels.hermes, portal: true, showClassicVoiceActivity: false }
  }

  return { label: labels.classic, portal: false, showClassicVoiceActivity: true }
}
