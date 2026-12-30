import type { MenuItemConstructorOptions } from 'electron'

import { registerArchiveUndoShortcut, requestUndo } from './archive-undo-shortcut'
import { registerPreviewSelectAll, requestSelectAll } from './select-all-shortcut'

/** Wire the renderer claims behind the Edit menu's routed items. Called from
 *  main after its single-instance gate (see each module's note). */
export function registerEditMenuShortcuts(): void {
  registerArchiveUndoShortcut()
  registerPreviewSelectAll()
}

/**
 * The Edit menu. Undo and Select All are not `role: 'undo'` / `'selectAll'`:
 * on macOS those accelerators claim ⌘Z / ⌘A before the page sees them.
 * `requestUndo` routes the chord to the renderer's focus-aware archive undo and
 * `requestSelectAll` to a focused file preview body, each falling back to the
 * native editing command otherwise.
 */
export function editMenuTemplate(isMac: boolean): MenuItemConstructorOptions[] {
  return [
    { click: requestUndo, label: 'Undo' },
    { role: 'redo' },
    { type: 'separator' },
    { role: 'cut' },
    { role: 'copy' },
    { role: 'paste' },
    // ⌘⇧V is only wired up by this item existing: an accelerator with no menu
    // entry is never translated into an editor command, so the chord was a
    // no-op in every input in the app. The composer inserts plain text on
    // every paste anyway, so this is the same result as ⌘V there — it's the
    // terminal, preview, and other editable surfaces that need the strip.
    { role: 'pasteAndMatchStyle' },
    { role: 'delete' },
    { accelerator: 'CmdOrCtrl+A', click: requestSelectAll, label: 'Select All' },
    ...(isMac
      ? ([
          { type: 'separator' },
          {
            label: 'Substitutions',
            submenu: [{ role: 'showSubstitutions' }, { type: 'separator' }, { role: 'toggleTextReplacement' }]
          }
        ] satisfies MenuItemConstructorOptions[])
      : [])
  ]
}
