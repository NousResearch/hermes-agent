// The single source of truth for rebindable desktop hotkeys.
//
// Each entry is pure metadata: an id, a category, and the default combo(s).
// Handlers are wired separately in `use-keybinds.ts` (they need React context
// like navigate / theme); labels come from i18n (`t.keybinds.actions[id]`). To
// add a hotkey, add a row here and a handler there — nothing else.

import { atom, computed, onMount, type ReadableAtom } from 'nanostores'

import { $registryVersion, registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'
import { hostHas } from '@/lib/host-capabilities'
import { isLinuxPlatform, isMacPlatform } from '@/lib/platform'

import { inChromiumAppWindow } from './app-window'

export type KeybindCategory = 'composer' | 'profiles' | 'session' | 'navigation' | 'view' | 'editor'

// A browser tab acts on some chords before the page sees the keydown: new
// window / tab / private window, close tab / window, reopen tab, and tab
// cycling (Chrome, Edge and Firefox: Ctrl/⌘+N, T, W, their Shift forms,
// Ctrl+Tab, Ctrl+PageUp/PageDown). Actions bound there get a browser default
// instead: Alt + the same key on Windows and Linux (plain left Alt types no
// character there; AltGr arrives as Ctrl+Alt or AltGraph), ⌃⌘ + the same key
// on macOS (Option types a character). Alt+Tab is the OS window switcher, so
// tab cycling takes ] and [. Native Desktop keeps the native chords.
//
// A Chromium app window (Install / "Open as window", `--app=`) reserves none
// of them (see app-window.ts). Off macOS it keeps the native Ctrl chords, the
// same ones Desktop ships; macOS keeps ⌃⌘ either way. The window kind can
// change without a reload ("Open in Chrome"), so these rows resolve their
// defaults on every read and the bindings store follows the change.

interface BrowserChords {
  /** Omitted: the native default already reaches the page on macOS. */
  mac?: string
  other: string
}

// A browser tab's own Back/Forward chords walk the same (hash) history, so it binds none; an installed
// Chromium app window has no toolbar and keeps them, following a live move into or out of one.
function historyAction(id: string, mac: string, other: string): KeybindActionMeta {
  const combo = isMacPlatform() ? mac : other
  const browserHost = hostHas('browserShortcutDefaults')

  return {
    id,
    category: 'navigation',
    get defaults() {
      return browserHost && !inChromiumAppWindow() ? [] : [combo]
    },
    // ⌘[ / ⌘] indent in a code editor and Alt+←/→ jump words: inside an editable target the chord
    // is an edit, and navigating away there could drop unsaved changes.
    editableTargetPolicy: 'never'
  }
}

// The host and platform are fixed for the page's life; only the window kind
// moves, so a Windows/Linux browser row reads it on every access.
function hostAction(
  id: string,
  category: KeybindCategory,
  native: readonly string[],
  browser: BrowserChords
): KeybindActionMeta {
  if (!hostHas('browserShortcutDefaults')) {
    return { id, category, defaults: native }
  }

  if (isMacPlatform()) {
    return { id, category, defaults: browser.mac ? [browser.mac] : native }
  }

  const tab = [browser.other]

  return {
    id,
    category,
    get defaults() {
      return inChromiumAppWindow() ? native : tab
    },
    everyDefault: [...native, ...tab],
    // Alt+letter has no Cmd/Ctrl, so it needs the editable-target opt-in to
    // fire from the composer the way the native ⌘/Ctrl chord does. Fixed, not
    // keyed on the window kind: a user's Alt rebind outlives a move into an
    // app window, and the Ctrl defaults there pass the input gate anyway.
    editableTargetPolicy: 'modified'
  }
}

// Linux desktops take Ctrl+Alt+arrows for workspaces and window tiling, so pane focus ships on
// Alt+Shift there. No Ctrl/⌘ in that chord, hence the editable-target opt-in to fire from the composer.
// On macOS a browser tab uses ⌥⌘ + arrows itself (its tabs, and page to toolbar), so there they ship unbound.
function paneFocusAction(side: 'left' | 'right' | 'up' | 'down'): KeybindActionMeta {
  const id = `view.focusPane${side[0].toUpperCase()}${side.slice(1)}`
  const defaults = [isLinuxPlatform() ? `alt+shift+${side}` : `mod+alt+${side}`]

  // Assigned, not spread: `defaults` is a getter that must keep following the window.
  return Object.assign(browserTabUnboundAction(id, 'view', defaults, { otherBrowserTabKeepsNative: true }), {
    editableTargetPolicy: 'modified' as const
  })
}

// The self-referential opener — bound + dispatched like any action, but shown in
// the panel subtitle (not as its own row).
export const KEYBIND_PANEL_ACTION = 'keybinds.openPanel'

// `editor` holds only fixed rows. `view` is the catch-all for layout, appearance,
// and the panel-opener.
export const KEYBIND_CATEGORIES: readonly KeybindCategory[] = [
  'composer',
  'profiles',
  'session',
  'navigation',
  'view',
  'editor'
]

export interface KeybindActionMeta {
  id: string
  category: KeybindCategory
  /** Default combos. Empty = shipped unbound (user can assign one). */
  defaults: readonly string[]
  /** Its defaults in every kind of browser window, when `defaults` follows the window. */
  everyDefault?: readonly string[]
  /** Display label for CONTRIBUTED actions (built-ins use i18n). */
  label?: string
  /**
   * The handler may decline (return `false`) when its context does not
   * apply, handing the chord to the next action bound to it. Sharing a combo
   * with a later action is then layering, not a conflict.
   */
  passthrough?: true
  /** `modified`: a combo carrying a non-Shift modifier may fire while an
   *  editable target (the composer) has focus, beyond the global combo-safety
   *  policy in `actionAllowedInInput`. Bare/shift-only rebinds never qualify,
   *  so a text key stays typing-safe (#71627). `never`: no combo fires while an
   *  editable target has focus, not even a primary-modifier chord. `composer`: like
   *  `modified`, but only in a chat's message box; a terminal, a search field or the
   *  editor of an earlier message keeps its own Alt chords (Alt+D erases a word). */
  editableTargetPolicy?: 'composer' | 'modified' | 'never'
}

// Positional switch slots for *named* profiles: ⌘1…⌘9 for profiles 1-9, then
// ⌘⌥1…⌘⌥9 for 10-18. The default profile gets the two-key mnemonic ⌘D (see
// `profile.default`) — ⌘` is macOS-reserved (window cycling) and ⌘0 is reset-zoom.
export const PROFILE_SLOT_COUNT = 18

function comboForSlot(slot: number): string {
  return slot <= 9 ? `mod+${slot}` : `mod+alt+${slot - 9}`
}

// Browsers do not reserve Ctrl/Cmd+1..9 (or Alt+1..9 on Linux) ahead of page JS, so claiming
// them in a browser tab cancels tab switching; an installed Chromium app window has no tab strip.
function browserTabUnboundAction(
  id: string,
  category: KeybindCategory,
  native: readonly string[],
  options: { macBrowserTabKeepsNative?: boolean; otherBrowserTabKeepsNative?: boolean; passthrough?: true } = {}
): KeybindActionMeta {
  const yieldsToBrowserTab =
    hostHas('browserShortcutDefaults') &&
    !(isMacPlatform() ? options.macBrowserTabKeepsNative : options.otherBrowserTabKeepsNative)

  return {
    id,
    category,
    get defaults() {
      return yieldsToBrowserTab && !inChromiumAppWindow() ? [] : native
    },
    everyDefault: native,
    ...(options.passthrough ? { passthrough: true as const } : {})
  }
}

const PROFILE_SWITCH_ACTIONS: KeybindActionMeta[] = Array.from({ length: PROFILE_SLOT_COUNT }, (_, i) => {
  const slot = i + 1
  const combo = comboForSlot(slot)

  return slot <= 9
    ? browserTabUnboundAction(`profile.switch.${slot}`, 'profiles', [combo])
    : { id: `profile.switch.${slot}`, category: 'profiles' as const, defaults: [combo] }
})

// Positional tab-slot jumps — activate the Nth visible tab of the zone under
// the pointer (else the focused zone, else the workspace's). They share
// ⌘1…⌘9 with the profile switchers and pass through when no eligible tab
// strip exists, so the same chord is "tab N" over a strip and "profile N"
// anywhere else (#92569: the two are separate actions, so rebinding either
// changes only that one).
export const TAB_SLOT_COUNT = 9

const TAB_SLOT_ACTIONS: KeybindActionMeta[] = Array.from({ length: TAB_SLOT_COUNT }, (_, i) =>
  browserTabUnboundAction(`view.tabSlot.${i + 1}`, 'view', [comboForSlot(i + 1)], { passthrough: true })
)

// Positional jumps — ^1…^9, mirroring profiles' ⌘1…⌘9.
export const SESSION_SLOT_COUNT = 9

const SESSION_SLOT_ACTIONS: KeybindActionMeta[] = Array.from({ length: SESSION_SLOT_COUNT }, (_, i) =>
  browserTabUnboundAction(`session.slot.${i + 1}`, 'session', [`ctrl+${i + 1}`], { macBrowserTabKeepsNative: true })
)

// An Alt chord the user gives one of these runs from the message box too. Not on macOS: Option+letter
// types a character there (⌥⇧A is Å), so with the cursor in text it stays text; ⌘ and ⌃ chords
// always run.
const altChordWhileTyping: Pick<KeybindActionMeta, 'editableTargetPolicy'> = isMacPlatform()
  ? {}
  : { editableTargetPolicy: 'composer' }

export const KEYBIND_ACTIONS: readonly KeybindActionMeta[] = [
  // ── Composer ─────────────────────────────────────────────────────────────
  // Soft `/` / Enter focus (gated); other printables type-to-focus unbound.
  { id: 'composer.focus', category: 'composer', defaults: ['/', 'enter'] },
  // ⌘⇧M — "m" for model; the convention chat apps converged on (LibreChat,
  // Open WebUI, and Cherry Studio all ship the same chord). Opens the pill's
  // live dropdown on the pane under the pointer, else the active composer.
  { id: 'composer.modelPicker', category: 'composer', defaults: ['mod+shift+m'] },
  // Voice conversation toggle. On macOS that's literally ⌃B — distinct from
  // the ⌘B sidebar toggle. Off macOS `ctrl` folds to `mod`, so ⌃B IS the
  // sidebar chord. Ship ⌃⌥V there ("v" for voice) instead of stealing mod+b
  // or leaving the action unbound.
  { id: 'composer.voice', category: 'composer', defaults: isMacPlatform() ? ['ctrl+b'] : ['mod+alt+v'] },
  // Dictation is one keystroke away (⌃⇧D / Ctrl+Shift+D): the mic's own shortcut, invoked from
  // the composer where the user is already typing, so a modified chord may fire in the editor.
  { id: 'composer.dictate', category: 'composer', defaults: ['ctrl+shift+d'], editableTargetPolicy: 'modified' },
  // Reasoning level up/down — one notch through off → minimal → … → xhigh,
  // clamped at the ends (#71627). Unbound: the chords a user
  // picks (Alt+., Ctrl+Alt+↑, Numpad +/- …) are too personal to claim by
  // default. `editableTargetPolicy` lets a MODIFIED combo fire while the
  // composer has focus; bare/shift-only rebinds stay typing-safe.
  { id: 'composer.reasoningUp', category: 'composer', defaults: [], editableTargetPolicy: 'modified' },
  { id: 'composer.reasoningDown', category: 'composer', defaults: [], editableTargetPolicy: 'modified' },

  // ── Profiles ─────────────────────────────────────────────────────────────
  // Tab-slot actions BEFORE profile switchers: they claim ⌘1…⌘9 first and
  // pass through to the profile switch when no tab strip is eligible.
  ...TAB_SLOT_ACTIONS,
  { id: 'profile.default', category: 'profiles', defaults: ['mod+d'] },
  ...PROFILE_SWITCH_ACTIONS,
  { id: 'profile.next', category: 'profiles', defaults: ['mod+shift+]'] },
  { id: 'profile.prev', category: 'profiles', defaults: ['mod+shift+['] },
  { id: 'profile.toggleAll', category: 'profiles', defaults: ['mod+shift+0'] },
  { id: 'profile.create', category: 'profiles', defaults: [] },

  // The Agents page's "New agent" takes the new-chat chord there (its row draws the keycaps) and
  // passes it through to `session.new` everywhere else, so it must stay listed before it.
  // Assigned, not spread: a browser row's `defaults` is a getter that must keep following the window.
  Object.assign(hostAction('agents.new', 'profiles', ['mod+n'], { mac: 'mod+ctrl+n', other: 'alt+n' }), {
    passthrough: true as const
  }),

  // ── Session ──────────────────────────────────────────────────────────────
  // `shift+n` was dropped from the defaults (#76185): a bare shifted letter
  // hijacked normal typing — pressing uppercase N outside an input (or via an
  // IME) created a new session unexpectedly.
  hostAction('session.new', 'session', ['mod+n'], { mac: 'mod+ctrl+n', other: 'alt+n' }),
  hostAction('session.newTab', 'session', ['mod+t'], { mac: 'mod+ctrl+t', other: 'alt+t' }),
  hostAction('session.newWindow', 'session', ['mod+shift+n'], { mac: 'mod+ctrl+shift+n', other: 'alt+shift+n' }),
  // ⌃Tab / ⌃⇧Tab — the universal tab-cycle chord. Literally Control, not Cmd
  // (macOS reserves Cmd+Tab for app switching); see `ctrl` in combo.ts.
  hostAction('session.next', 'session', ['ctrl+tab', 'ctrl+pagedown'], { mac: 'mod+ctrl+]', other: 'alt+]' }),
  hostAction('session.prev', 'session', ['ctrl+shift+tab', 'ctrl+pageup'], { mac: 'mod+ctrl+[', other: 'alt+[' }),
  ...SESSION_SLOT_ACTIONS,
  { id: 'session.focusSearch', category: 'session', defaults: ['mod+shift+f'] },
  { id: 'session.togglePin', category: 'session', defaults: [], ...altChordWhileTyping },
  { id: 'conversation.scrollPageUp', category: 'session', defaults: ['pageup'] },
  { id: 'conversation.scrollPageDown', category: 'session', defaults: ['pagedown'] },
  // Archive the active session. Ships unbound (like `session.togglePin`) so an
  // irreversible-feeling, mouse-only action doesn't silently claim a chord for
  // every user — surfaced in the panel for opt-in binding (the issue suggests
  // ⌘⇧⌫ / Ctrl+Shift+⌫). Like the pin, an assigned Alt chord must also fire
  // from the composer, which usually has focus.
  { id: 'session.archive', category: 'session', defaults: [], ...altChordWhileTyping },
  // ⌘Z / Ctrl+Z — undo the last archive, matching Mail and Finder. Never fires
  // from an editable target, so the input keeps its own text undo. Ships bound
  // (unlike `session.archive`) because undo is the safety net, not the action.
  { id: 'session.undoArchive', category: 'session', defaults: ['mod+z'], editableTargetPolicy: 'never' },
  // ⌘⇧B — "b" for branch: spin up a new git worktree from the active repo.
  { id: 'workspace.newWorktree', category: 'session', defaults: ['mod+shift+b'] },
  // ⌘O — the editor-standard "open folder" chord (VS Code ⌘O, Zed's
  // workspace::Open). Picks a folder and opens it as a project (upsert:
  // enters the owning project when one exists, else creates one), landing on
  // a fresh session anchored there.
  { id: 'workspace.openFolder', category: 'session', defaults: ['mod+o'] },

  // ── Navigation ───────────────────────────────────────────────────────────
  { id: 'nav.commandPalette', category: 'navigation', defaults: ['mod+k', 'mod+p'] },
  { id: 'nav.commandCenter', category: 'navigation', defaults: ['mod+.'] },
  { id: 'nav.settings', category: 'navigation', defaults: ['mod+,'] },
  { id: 'nav.profiles', category: 'navigation', defaults: [] },
  { id: 'nav.capabilities', category: 'navigation', defaults: [] },
  { id: 'nav.messaging', category: 'navigation', defaults: [] },
  { id: 'nav.artifacts', category: 'navigation', defaults: [] },
  { id: 'nav.cron', category: 'navigation', defaults: [] },
  { id: 'nav.agents', category: 'navigation', defaults: [] },
  // The band's Back/Forward (see historyAction for which windows bind them).
  historyAction('nav.back', 'mod+[', 'alt+left'),
  historyAction('nav.forward', 'mod+]', 'alt+right'),

  // ── View (layout + appearance + the shortcuts panel itself) ───────────────
  { id: 'view.toggleSidebar', category: 'view', defaults: ['mod+b'] },
  // Expose the sidebar's mouse-only grouping control to keyboard-first users.
  // Ships unbound so it is opt-in and cannot claim another global chord.
  { id: 'view.cycleSidebarGrouping', category: 'view', defaults: [] },
  { id: 'view.toggleRightSidebar', category: 'view', defaults: ['mod+j'] },
  // ⌘⇧S — "s" for status bar. VS Code ships
  // `workbench.action.toggleStatusbarVisibility` unbound (it's a chord-free
  // gap in their View family) and Hermes has no chord dispatcher, so this
  // takes the nearest free single combo instead of a ⌘K ⌘S two-stroke.
  // Offered only where the shell has a strip (store/keybinds.ts declares it).
  { id: 'view.toggleStatusbar', category: 'view', defaults: ['mod+shift+s'] },
  // ⌥⌘T — "t" for tabs, reaching past ⇧ because ⌘⇧T is reopen-closed-tab
  // everywhere. Ships BOUND, unlike VS Code's settings-only tab-bar switch:
  // here the hide can take away every other affordance the zone had, so the
  // way back has to already exist. (⌥+letter emits a symbol on macOS; the
  // binding resolves through KeyT via comboFromEvent's `event.code` fallback.)
  { id: 'view.toggleTabStrip', category: 'view', defaults: ['mod+alt+t'] },
  // Unbound: the rail is a one-time preference, not something to flip mid-chat.
  { id: 'view.toggleProfileRail', category: 'view', defaults: [] },
  // Unbound for the same reason: Simple ↔ Advanced is a stance, not a view
  // toggle; ⌘K, the layout editor and Settings → Appearance are its doors.
  { id: 'view.toggleSimpleMode', category: 'view', defaults: [] },
  // ⌘G — "g" for git; the review pane is the source-control view.
  { id: 'view.toggleReview', category: 'view', defaults: ['mod+g'] },
  { id: 'view.showFiles', category: 'view', defaults: [] },
  // ⌘⇧L — "L" for location, the address-bar chord every browser shares. Plain
  // ⌘L is the terminal's selection shortcut, hence the shift.
  { id: 'view.showBrowser', category: 'view', defaults: ['mod+shift+l'] },
  // ⌘⇧H — "h" for HUD. Enters/leaves the chrome-free floating chat: the app
  // window steps aside and a composer + live reply float over whatever the
  // user is working in. Ships bound because the whole point is leaving the app
  // without reaching for it — but the titlebar button is the discoverable door.
  { id: 'view.toggleHud', category: 'view', defaults: ['mod+shift+h'] },
  // Control+` everywhere (literal `ctrl`, NOT `mod`): ⌘` is macOS-reserved for
  // cycling app windows, so VS Code/Cursor/Zed bind the terminal to Ctrl+` on
  // every platform. Off macOS `ctrl` folds to `mod` (= Ctrl), so it's unchanged.
  // Toggle reveals the terminal (opening one if none exist); Shift spawns a new one.
  { id: 'view.showTerminal', category: 'view', defaults: ['ctrl+`'] },
  { id: 'view.newTerminal', category: 'view', defaults: ['ctrl+shift+`'] },
  // Same Ctrl(+Shift) terminal family: arrows walk the (vertical) tab rail, W
  // kills the active one. ⌘W is taken (close preview tab) and ⌘⇧[ ] are profiles,
  // so these stay on `ctrl` — distinct on macOS, folding to Ctrl elsewhere.
  { id: 'view.nextTerminal', category: 'view', defaults: ['ctrl+shift+down'] },
  { id: 'view.prevTerminal', category: 'view', defaults: ['ctrl+shift+up'] },
  hostAction('view.closeTerminal', 'view', ['ctrl+shift+w'], { other: 'alt+shift+w' }),
  // ⌘\ — the backslash reads like a mirror line flipping the layout.
  { id: 'view.flipPanes', category: 'view', defaults: ['mod+\\'] },
  // ⌥⌘ (Windows Ctrl+Alt, Linux Alt+Shift) + arrows move focus to the pane on that side. Not Control +
  // H/J/K/L: off macOS those are the command palette (K), the right sidebar (J) and the composer (L),
  // and on macOS they edit text.
  paneFocusAction('left'),
  paneFocusAction('right'),
  paneFocusAction('up'),
  paneFocusAction('down'),
  // Bare keys, but only for a pane the keys above moved to, or a menu opened from it; anywhere else
  // they decline, and the key types into the chat or does what the focused control does with it.
  { id: 'view.focusItemUp', category: 'view', defaults: ['up', 'k'], passthrough: true },
  { id: 'view.focusItemDown', category: 'view', defaults: ['down', 'j'], passthrough: true },
  { id: 'view.focusItemLeft', category: 'view', defaults: ['left', 'h'], passthrough: true },
  { id: 'view.focusItemRight', category: 'view', defaults: ['right', 'l'], passthrough: true },
  { id: 'view.openItemMenu', category: 'view', defaults: ['m'], passthrough: true },
  // ⌘W closes the focused zone's active tab — its own tab strip (preview) or
  // the tree tab (session tiles, files, terminal). The uncloseable workspace
  // is a no-op. ⌘⇧T reopens the last closed tab where it was.
  hostAction('view.closeTab', 'view', ['mod+w'], { mac: 'mod+ctrl+w', other: 'alt+w' }),
  hostAction('view.reopenTab', 'view', ['mod+shift+t'], { mac: 'mod+ctrl+shift+t', other: 'alt+shift+t' }),
  // ⌘F — open the find-in-page bar. `actionAllowedInInput` lets this action
  // fire from inside a textarea / contenteditable (matches browser behavior
  // so typing in the composer and pressing ⌘F focuses find, not 'f').
  { id: 'view.findInPage', category: 'view', defaults: ['mod+f'] },
  // ⌘G / ⌘⇧G step matches — the platform-standard find-next/find-previous
  // pair (Chrome, Safari, VS Code, and Claude Desktop all ship it). No
  // `defaults` here on purpose: ⌘G already belongs to `view.toggleReview`,
  // and shipping a duplicate default would flag a permanent conflict in the
  // keybinds panel. While the find bar is OPEN, its capture-phase listener
  // claims ⌘G/⌘⇧G and stops propagation (see components/find-bar.tsx), so
  // stepping works out of the box and the review toggle keeps the key the
  // rest of the time. These entries exist so the panel documents the pair
  // and a user who prefers a dedicated chord can bind one.
  { id: 'view.findNext', category: 'view', defaults: [] },
  { id: 'view.findPrevious', category: 'view', defaults: [] },
  // ⌘E — "e" for edit: opens the editor on the file preview on screen. `passthrough` and `never`:
  // Ctrl+E is end-of-line in a terminal, and the key belongs to any text field that has focus.
  { id: 'view.editPreview', category: 'view', defaults: ['mod+e'], editableTargetPolicy: 'never', passthrough: true },
  { id: 'appearance.toggleMode', category: 'view', defaults: ['shift+x'] },
  { id: 'keybinds.openPanel', category: 'view', defaults: ['mod+/'] }
]

export const KEYBIND_ACTION_IDS: readonly string[] = KEYBIND_ACTIONS.map(action => action.id)

// The built-in actions a plugin may run by id (`ctx.runAction`, see
// plugin-actions.ts): view / navigation only. Nothing destructive, nothing
// that switches profile / model, spawns a shell, or opens native dialogs.
export const PLUGIN_APP_ACTIONS = [
  // Panels and layout
  'view.showBrowser',
  'view.showFiles',
  'view.toggleSidebar',
  'view.toggleRightSidebar',
  'view.toggleReview',
  'view.toggleStatusbar',
  'view.findInPage',
  // Composer and chat
  'composer.focus',
  'session.new',
  'session.focusSearch',
  'conversation.scrollPageUp',
  'conversation.scrollPageDown',
  // Navigation
  'nav.commandPalette',
  'nav.settings',
  'nav.profiles',
  'nav.capabilities',
  'nav.messaging',
  'nav.artifacts',
  'nav.cron',
  'nav.agents',
  'keybinds.openPanel'
] as const

/** An app action id a plugin may run with `ctx.runAction`. */
export type PluginAppActionId = (typeof PLUGIN_APP_ACTIONS)[number]

const ACTION_BY_ID = new Map(KEYBIND_ACTIONS.map(action => [action.id, action]))

// ── Contributed actions — the `keybinds` registry area ──────────────────────
// Same declarative schema as every other surface: a data contribution carries
// the action's metadata AND its handler. Contributed actions are first-class:
// they dispatch, appear in the panel, are rebindable, and their overrides
// persist exactly like built-ins. Built-in ids can't be shadowed.

export const KEYBINDS_AREA = 'keybinds'

/** Payload of a `keybinds` data contribution. */
export interface KeybindContribution {
  id: string
  /** Panel section. Defaults to `view`. */
  category?: KeybindCategory
  /** Default combos (canonical form, e.g. `mod+shift+\\`). Empty = unbound. */
  defaults?: readonly string[]
  label: string
  run: () => void
}

// React consumers pass their `useContributions(KEYBINDS_AREA)` snapshot in:
// with React Compiler enabled, an independently-called `contributedKeybinds()`
// can stay memoized across a late registration the subscription DID deliver.
export function contributedKeybinds(
  contributions: readonly Contribution[] = registry.getArea(KEYBINDS_AREA)
): KeybindContribution[] {
  return contributions
    .map(c => c.data as KeybindContribution)
    .filter(k => Boolean(k?.id && k.label) && typeof k?.run === 'function' && !ACTION_BY_ID.has(k.id))
}

/** Built-ins + contributed, offered here or not: one metadata list for bindings, dispatch and
 *  conflicts, which must not change when a shell flip makes an action unavailable. */
export function keybindActionCatalog(contributions?: readonly Contribution[]): KeybindActionMeta[] {
  return [
    ...KEYBIND_ACTIONS,
    ...contributedKeybinds(contributions).map(k => ({
      id: k.id,
      category: k.category ?? ('view' as const),
      defaults: k.defaults ?? [],
      label: k.label
    }))
  ]
}

const availability = new Map<string, ReadableAtom<boolean>>()

// Bumped whenever a declared availability changes, so `$offeredKeybindActions` recomputes. It
// watches the declared stores only while something watches it: a declaration made at import never
// evaluates window state (the window kind) before the app reads it.
const $keybindAvailability = atom(0)
const availabilityWatches = new Map<string, () => void>()

const bumpAvailability = () => $keybindAvailability.set($keybindAvailability.get() + 1)

const watchAvailability = (id: string, $available: ReadableAtom<boolean>) => {
  availabilityWatches.get(id)?.()
  availabilityWatches.set(id, $available.listen(bumpAvailability))
}

onMount($keybindAvailability, () => {
  availability.forEach(($available, id) => watchAvailability(id, $available))

  return () => {
    availabilityWatches.forEach(stop => stop())
    availabilityWatches.clear()
  }
})

/** A window-dependent command declares when it does anything here, as a store, so this table stays
 *  free of app state (store/keybinds.ts makes the declarations). An unavailable action keeps its
 *  bindings and conflicts (a shell flip brings its context back) but leaves the shortcut map, and
 *  the dispatcher lets its chord through instead of swallowing it. */
export function declareKeybindAvailability(id: string, $available: ReadableAtom<boolean>): void {
  availability.set(id, $available)

  if ($keybindAvailability.lc > 0) {
    watchAvailability(id, $available)
    bumpAvailability()
  }
}

export function keybindActionAvailable(id: string): boolean {
  return availability.get(id)?.get() ?? true
}

/** The actions this window offers right now: what the shortcut map lists. */
export function allKeybindActions(contributions?: readonly Contribution[]): KeybindActionMeta[] {
  return keybindActionCatalog(contributions).filter(action => keybindActionAvailable(action.id))
}

/** `allKeybindActions` as a store for a list that must stay live: it follows late plugin
 *  registrations and a runtime shell flip, which a memoized `allKeybindActions(contributions)`
 *  call (React Compiler keys it on `contributions` alone) would miss. */
export const $offeredKeybindActions = computed([$registryVersion, $keybindAvailability], () => allKeybindActions())

export function keybindAction(id: string): KeybindActionMeta | undefined {
  return ACTION_BY_ID.get(id) ?? keybindActionCatalog().find(action => action.id === id)
}

/** True when `combo` carries a modifier beyond Shift (mod, ctrl, or alt). */
function comboHasNonShiftModifier(combo: string): boolean {
  const parts = combo.split('+')

  return parts.slice(0, -1).some(part => part !== 'shift')
}

/** An action's own allowance for firing inside an editable target: the
 *  `editableTargetPolicy` gate that `actionAllowedInInput` consults. Only a
 *  combo with a real modifier qualifies — a bare or shift-only rebind stays
 *  with the input so it can never hijack typing. */
export function keybindActionAllowedInEditableTarget(id: string, combo: string, inMessageBox = false): boolean {
  const policy = keybindAction(id)?.editableTargetPolicy

  return (policy === 'modified' || (policy === 'composer' && inMessageBox)) && comboHasNonShiftModifier(combo)
}

/** True when the action never fires while an editable target has focus. */
export function keybindActionYieldsToEditableTarget(id: string): boolean {
  return keybindAction(id)?.editableTargetPolicy === 'never'
}

/** The contributed handler for an action id (built-ins wire theirs in use-keybinds). */
export function contributedKeybindHandler(id: string): (() => void) | undefined {
  return contributedKeybinds().find(k => k.id === id)?.run
}

export type KeybindBindings = Record<string, string[]>

export function defaultBindings(): KeybindBindings {
  return Object.fromEntries(keybindActionCatalog().map(action => [action.id, [...action.defaults]]))
}

// Fixed, non-rebindable shortcuts surfaced read-only in the panel so the map is
// complete. `keys` are canonical tokens run through `formatCombo` for display
// (single symbols like "@" / "/" pass through unchanged). Categories listed here
// render after the rebindable ones.
export interface KeybindReadonly {
  id: string
  category: KeybindCategory
  keys: readonly string[]
}

export const KEYBIND_READONLY: readonly KeybindReadonly[] = [
  { id: 'composer.send', category: 'composer', keys: ['enter'] },
  { id: 'composer.newline', category: 'composer', keys: ['shift+enter'] },
  { id: 'composer.steer', category: 'composer', keys: ['enter'] },
  { id: 'composer.queue', category: 'composer', keys: ['mod+enter'] },
  { id: 'composer.sendQueued', category: 'composer', keys: ['mod+shift+k'] },
  { id: 'composer.mention', category: 'composer', keys: ['@'] },
  { id: 'composer.slash', category: 'composer', keys: ['/'] },
  { id: 'composer.help', category: 'composer', keys: ['?'] },
  { id: 'composer.history', category: 'composer', keys: ['up', 'down'] },
  { id: 'composer.cancel', category: 'composer', keys: ['escape'] },
  // ⌘/Ctrl+L moves focus to the composer from anywhere, like the address-bar
  // chord in a browser. The row reuses the id of the rebindable soft-focus
  // action above. As a result, the panel shows one "Focus composer" label
  // for both. The row is fixed because the selection shortcut below uses the
  // same chord. Who claims a contested press: see the priority ladder in
  // app/chat/composer/focus-chord.ts.
  { id: 'composer.focus', category: 'composer', keys: ['mod+l'] },
  // Fixed, context-local shortcuts, listed so users can find them. This row
  // uses the same ⌘/Ctrl+L chord as `composer.focus` above. It is the
  // selection half of the chord: the selected text (terminal text, preview
  // lines) goes into the composer as context.
  { id: 'view.selectionToComposer', category: 'view', keys: ['mod+l'] },
  // Terminal clipboard. ⌘C/⌘V on macOS, Ctrl+Shift+C/V elsewhere — matching VS
  // Code. Plain Ctrl+C also copies when text is selected (Windows Terminal /
  // Tabby behavior); with no selection it stays SIGINT, so it isn't listed.
  { id: 'view.terminalCopy', category: 'view', keys: isMacPlatform() ? ['mod+c'] : ['mod+shift+c'] },
  { id: 'view.terminalPaste', category: 'view', keys: isMacPlatform() ? ['mod+v'] : ['mod+shift+v'] },
  // Global OS chord registered in main while HUD mode is up.
  { id: 'hud.snapToPointer', category: 'view', keys: ['mod+shift+g'] },
  // Answered while a Browser page has the keyboard; right-rail/preview-page-commands.ts reads its keys here.
  { id: 'browser.reload', category: 'view', keys: ['mod+r', 'f5'] },
  { id: 'browser.hardReload', category: 'view', keys: ['mod+shift+r'] },
  { id: 'browser.address', category: 'view', keys: ['mod+l'] },
  { id: 'browser.print', category: 'view', keys: ['mod+p'] },
  // The file editor's own keymap (components/chat/code-editor.tsx), so these keys can be found.
  { id: 'editor.save', category: 'editor', keys: ['mod+s', 'mod+enter'] },
  { id: 'editor.comment', category: 'editor', keys: ['mod+/'] },
  { id: 'editor.indent', category: 'editor', keys: ['tab', 'mod+]'] },
  { id: 'editor.outdent', category: 'editor', keys: ['shift+tab', 'mod+['] },
  { id: 'editor.moveLine', category: 'editor', keys: ['alt+up', 'alt+down'] },
  { id: 'editor.deleteLine', category: 'editor', keys: ['mod+shift+k'] },
  { id: 'editor.undo', category: 'editor', keys: ['mod+z'] },
  { id: 'editor.redo', category: 'editor', keys: isMacPlatform() ? ['mod+shift+z'] : ['mod+y'] },
  { id: 'editor.cancel', category: 'editor', keys: ['escape'] }
]
