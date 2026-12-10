/**
 * Soft focus / type-to-focus for the chat composer.
 *
 * On empty chat chrome, Enter focuses the composer; printable keys focus and
 * type. Bound shortcuts still win via the keybind index. Surfaces that own
 * keys (dialogs, menus, terminal, …) are left alone.
 */

import { $workspaceIsPage } from '@/app/routes'
import { queryAllVisible } from '@/components/pane-shell/pane-visibility'
import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $hoveredTreeGroup, $layoutTree, isPaneVisible } from '@/components/pane-shell/tree/store'
import { TILE_PANE_PREFIX } from '@/store/session-focus'
import { switcherActive } from '@/store/session-switcher'

import { isEditableTarget, isFocusWithin, OVERLAY_SURFACE } from './combo'

/** `composer.focus` defaults that need the surface/target gate. */
export const isComposerFocusSoftCombo = (combo: string) => combo === '/' || combo === 'enter'

/**
 * Character a soft `composer.focus` press (`/`) should forward into the composer.
 * Uses the event's own printable key when present rather than hardcoding `'/'`,
 * because `comboFromEvent` falls back to physical `Slash` → `'/'` whenever an
 * unshifted non-US layout (e.g. AZERTY `'!'`) or synthetic input (Playwright
 * `keyboard.type('?')` with `shiftKey: false`) produces a non-token glyph on
 * that physical key.
 */
export function composerFocusSoftTypeChar(event: KeyboardEvent, combo: string): string | undefined {
  return combo === '/' ? (typeToFocusChar(event) ?? '/') : undefined
}

const ENTER_ACTIVATES = [
  'a[href]',
  'button',
  'summary',
  'input',
  'textarea',
  'select',
  '[contenteditable=""]',
  '[contenteditable="true"]',
  '[role="button"]',
  '[role="checkbox"]',
  '[role="combobox"]',
  '[role="link"]',
  '[role="menuitem"]',
  '[role="menuitemcheckbox"]',
  '[role="menuitemradio"]',
  '[role="option"]',
  '[role="radio"]',
  '[role="switch"]',
  '[role="tab"]',
  '[role="treeitem"]'
].join(',')

// Blockers that live INSIDE a chat surface. Inactive tabs stay mounted, so this
// one has to be visible-scoped: a clarify card waiting in a background thread
// must not take the foreground composer's letter keys.
const BLOCKING_IN_SURFACE = '[data-clarify-choices]'

/** The layout-tree zone a pane is rendered in — see `tree/renderer/tree-group`. */
const TREE_GROUP = '[data-tree-group]'

/**
 * THE live clarify card — the single card whose shortcuts are armed right now.
 *
 * Exported because the card's own `keydown` handler has to resolve the same
 * element this module does. Both bind the same keys on `window`, so if they
 * disagree about which card is live they act for different sessions: this
 * resolver yields to the VISIBLE card, while a handler keyed on anything else
 * (mount order, say) answers one the user cannot see.
 *
 * Visible is not by itself an identity, though. A split layout puts two chat
 * surfaces on screen at once, so both cards clear the hidden-pane filter and
 * taking the first remaining DOM match would pick document ORDER — the earlier
 * zone would own the keys permanently and the other visible card could never
 * receive its shortcut. Break that tie on the SAME hovered → focused zone
 * ladder every tab verb already runs (`tabTargetGroup` in `tree/store`,
 * mirrored for the model hotkey by `composerTargetInHoveredZone`, #74447)
 * rather than inventing a second notion of which surface is "the" one.
 *
 * The last resort stays document order rather than null on purpose: when
 * neither rung names a zone that holds a card (pointer off every zone, nothing
 * interacted with yet) returning null would leave Enter doing nothing at all,
 * which is a worse regression than the single-card behaviour it replaces.
 */
export const visibleClarifyCard = (): HTMLElement | null => {
  const cards = queryAllVisible<HTMLElement>(BLOCKING_IN_SURFACE)

  // Overwhelmingly the common case — nothing to disambiguate, no store read.
  if (cards.length < 2) {
    return cards[0] ?? null
  }

  for (const zone of [$hoveredTreeGroup.get(), $activeTreeGroup.get()]) {
    const card = zone ? cards.find(el => el.closest<HTMLElement>(TREE_GROUP)?.dataset.treeGroup === zone) : undefined

    if (card) {
      return card
    }
  }

  return cards[0]
}

/** True when the focused control would normally handle Enter itself. */
export function isActivateOnEnterTarget(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null

  return Boolean(el && el !== document.body && el !== document.documentElement && el.closest(ENTER_ACTIVATES))
}

/**
 * True when a live clarify card binds THIS key, so type-to-focus must yield it.
 *
 * The card owns Enter plus the shortcuts it actually renders — `1..N` and
 * `A..` for its N choices. It does NOT own the
 * rest of the alphabet: typing a real message instead of picking an option is a
 * legitimate answer ("none of these"), and blanket-blocking every printable
 * left the user unable to start that message at all — the first letter vanished
 * and the composer never focused. Out-of-range keys fall through to the
 * composer, which skips the question on send.
 *
 * The choice count rides in the attribute's value, so this stays a DOM read
 * with no store coupling.
 */
export function clarifyCardOwnsKey(event: KeyboardEvent): boolean {
  const card = visibleClarifyCard()

  if (!card) {
    return false
  }

  if (event.key === 'Enter') {
    return true
  }

  // "Other" is the row past the last choice.
  const rows =
    Number(card.getAttribute('data-clarify-choices')) + (card.getAttribute('data-clarify-other') === 'false' ? 0 : 1)

  if (!Number.isFinite(rows)) {
    return false
  }

  const key = event.key.toLowerCase()

  if (key.length !== 1) {
    return false
  }

  const index = /^[1-9]$/.test(key) ? Number(key) - 1 : key >= 'a' && key <= 'z' ? key.charCodeAt(0) - 97 : -1

  return index >= 0 && index < rows
}

/**
 * Dialogs, menus, terminal, full pages, session switcher, and any open overlay —
 * they keep their keys, so type-to-focus / soft `/` / Enter stand down rather
 * than stealing keystrokes those surfaces own (or leaking them into the composer
 * mounted behind an overlay). A live clarify card is handled per-key by
 * `clarifyCardOwnsKey`, not here — it only owns its own shortcuts.
 */
/**
 * The terminal is showing in a chat's place: it is the active tab of a zone that
 * also stacks a chat pane, so the chat it replaced stays MOUNTED and hidden
 * behind it (keep-alive tabs). Type-to-focus and paste-to-focus have no visible
 * composer to aim at there, and the draft they write lands in a conversation
 * nobody can see — a typed shell command ends up as a chat message. They stand
 * down instead.
 */
export function terminalCoversChat(): boolean {
  if (!isPaneVisible('terminal')) {
    return false
  }

  const tree = $layoutTree.get()
  const group = tree ? findGroupOfPane(tree, 'terminal') : null

  return Boolean(
    group &&
      group.active === 'terminal' &&
      group.panes.some(id => id === 'workspace' || id.startsWith(TILE_PANE_PREFIX))
  )
}

export function composerFocusBlockedBySurface(): boolean {
  return (
    switcherActive() ||
    $workspaceIsPage.get() ||
    isFocusWithin('[data-terminal]') ||
    terminalCoversChat() ||
    Boolean(document.querySelector(OVERLAY_SURFACE))
  )
}

/** Printable `event.key` for type-to-focus, or null (modifiers / non-printables / IME). */
export function typeToFocusChar(event: KeyboardEvent): string | null {
  if (event.defaultPrevented || event.isComposing || event.metaKey || event.ctrlKey || event.altKey) {
    return null
  }

  // Length 1 ⇒ letter/digit/punct/space; Enter/Tab/Arrows/Dead/F-keys are longer.
  return event.key.length === 1 ? event.key : null
}

/**
 * Whether soft focus / type-to-focus may run.
 * `combo` is `/` | `enter` | `'type'` (unbound printable); other chords pass.
 */
export function composerFocusKeysAllowed(event: KeyboardEvent, combo: string): boolean {
  if (combo !== 'type' && !isComposerFocusSoftCombo(combo)) {
    return true
  }

  if (
    event.defaultPrevented ||
    event.isComposing ||
    isEditableTarget(event.target) ||
    composerFocusBlockedBySurface() ||
    clarifyCardOwnsKey(event)
  ) {
    return false
  }

  // Space activates focused buttons too; it must not become a composer draft.
  return !((combo === 'enter' || event.key === ' ') && isActivateOnEnterTarget(event.target))
}
