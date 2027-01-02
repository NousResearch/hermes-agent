import { atom } from 'nanostores'

import type { TerminalMenuHandle } from '@/app/right-sidebar/terminal/terminal-context-menu'

import type { ContextMenuDomTarget } from './target'

/** Spell-check facts for the open editable menu. They arrive AFTER the menu
 *  opens: Chromium reports them on the main-process `context-menu` event,
 *  which fires after the DOM gesture that opened the menu. */
export interface SpellcheckContext {
  misspelledWord: string
  suggestions: string[]
}

/** What the guest page reported for the click, straight off the webview's
 *  `context-menu` event. Unlike the DOM shape, spell-check facts ride along
 *  immediately — the guest event IS the Chromium report. */
export interface GuestMenuParams {
  /** Chromium's own availability verdict for the edit verbs at the click
   *  point. This is what grays out cut/copy/paste/select-all — the same
   *  source the native menu used. */
  editFlags: {
    canCopy: boolean
    canCut: boolean
    canPaste: boolean
    canSelectAll: boolean
  }
  dictionarySuggestions: string[]
  hasImageContents: boolean
  isEditable: boolean
  linkURL: string
  misspelledWord: string
  selectionText: string
  srcURL: string
}

/** Verbs the preview pane binds over its webview element (and the guest IPC
 *  for the two things the tag cannot do: image bytes and the dictionary). */
export interface GuestMenuHandle {
  addToDictionary: (word: string) => void
  copyImage: () => void
  editCommand: (command: 'copy' | 'cut' | 'paste' | 'selectAll') => void
  inspectElement: () => void
  /** The page as a whole. A step or a save that is not possible now is left out. */
  page?: {
    back?: () => void
    forward?: () => void
    print: () => void
    reload: () => void
    save?: () => void
  }
  replaceMisspelling: (word: string) => void
}

export type OpenContextMenu =
  | {
      kind: 'dom'
      x: number
      y: number
      target: ContextMenuDomTarget
      spellcheck: SpellcheckContext | null
    }
  | {
      kind: 'guest'
      x: number
      y: number
      params: GuestMenuParams
      guest: GuestMenuHandle
    }
  | {
      kind: 'terminal'
      x: number
      y: number
      terminal: TerminalMenuHandle
      /** Whether the clipboard held text when the menu opened (grays out
       *  Paste). Arrives async right after open; false until then. Unlike
       *  the dom menu — whose paste runs webContents.paste() in main and
       *  must NOT depend on this probe (#91553) — the terminal paste item
       *  inserts the readClipboard() text itself, so its gate and its
       *  action share one mechanism. */
      clipboardHasText: boolean
    }

/** The one open context menu, or null. A single atom because two context
 *  menus can never be open at once. */
export const $contextMenu = atom<null | OpenContextMenu>(null)

/** Read the clipboard and flag the OPEN terminal menu when text is
 *  available. The read is an IPC round-trip, so the menu opens first
 *  (empty-clipboard verdict) and the flag lands a tick later — same
 *  late-fact pattern as spellcheck. Guarded by identity: a stale read
 *  never flags a newer menu. */
function probeClipboard(opened: Extract<OpenContextMenu, { kind: 'terminal' }>): void {
  void window.hermesDesktop
    ?.readClipboard?.()
    .then((text: string) => {
      const current = $contextMenu.get()

      if (current === opened && current.kind === 'terminal' && text) {
        $contextMenu.set({ ...current, clipboardHasText: true })
      }
    })
    .catch(() => undefined)
}

/** Spell-check facts that arrived before the (deferred) DOM menu opened. Only
 *  the very next open may take them, and only within SPELLCHECK_EARLY_MS. */
const SPELLCHECK_EARLY_MS = 1000
let earlySpellcheck: { at: number; payload: SpellcheckContext } | null = null

export function openDomContextMenu(x: number, y: number, target: ContextMenuDomTarget): void {
  const early =
    earlySpellcheck && Date.now() - earlySpellcheck.at < SPELLCHECK_EARLY_MS ? earlySpellcheck.payload : null

  earlySpellcheck = null
  $contextMenu.set({ kind: 'dom', x, y, target, spellcheck: target.editable ? early : null })
}

export function openGuestContextMenu(x: number, y: number, params: GuestMenuParams, guest: GuestMenuHandle): void {
  $contextMenu.set({ kind: 'guest', x, y, params, guest })
}

export function openTerminalContextMenu(x: number, y: number, terminal: TerminalMenuHandle): void {
  const opened: OpenContextMenu = { kind: 'terminal', x, y, terminal, clipboardHasText: false }

  $contextMenu.set(opened)

  if (terminal.paste) {
    probeClipboard(opened)
  }
}

export function closeContextMenu(): void {
  $contextMenu.set(null)
}

/** Attach spell-check facts to the open editable menu. Chromium may report
 *  them before the deferred menu opens; then they wait for that open (see
 *  openDomContextMenu). Ignored when the click was not in an editable — the
 *  forward always belongs to the gesture that opened the current menu. */
export function augmentSpellcheck(payload: SpellcheckContext): void {
  const open = $contextMenu.get()

  if (!open && payload.misspelledWord) {
    earlySpellcheck = { at: Date.now(), payload }

    return
  }

  if (!open || open.kind !== 'dom' || !open.target.editable || !payload.misspelledWord) {
    return
  }

  $contextMenu.set({ ...open, spellcheck: payload })
}
