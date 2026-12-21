import type { MenuItemConstructorOptions } from 'electron'

import { requestUndo } from './archive-undo-shortcut'

/**
 * The Edit menu. Undo is not `role: 'undo'`: on macOS that accelerator claims
 * ⌘Z before the page sees it. `requestUndo` routes the chord to the renderer's
 * focus-aware archive undo, or the native editing command otherwise.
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
    { role: 'selectAll' },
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
