import type { Translations } from '@/i18n'
import { type IconComponent, Keyboard } from '@/lib/icons'
import { contributedKeybindHandler, type KeybindActionMeta } from '@/lib/keybinds/actions'
import { runBuiltinAction } from '@/lib/keybinds/plugin-actions'

export interface KeybindActionPaletteRow {
  action: string
  icon: IconComponent
  id: string
  keywords: string[]
  label: string
  run: () => void
}

/** One ⌘K row per offered keybind action the palette does not list yet. The
 *  `action` id renders the user's live combo beside the Keyboard Shortcuts name. */
export function keybindActionRows(
  actions: readonly KeybindActionMeta[],
  t: Translations,
  existing: ReadonlySet<string>
): KeybindActionPaletteRow[] {
  const labels: Record<string, string | undefined> = t.keybinds.actions

  return actions
    .filter(action => !existing.has(action.id))
    .map(action => ({
      action: action.id,
      icon: Keyboard,
      id: `keybind-${action.id}`,
      keywords: [t.keybinds.title, t.keybinds.categories[action.category], 'shortcut', 'keybind'],
      label: action.label ?? labels[action.id] ?? action.id,
      run: () => {
        if (!runBuiltinAction(action.id)) {
          contributedKeybindHandler(action.id)?.()
        }
      }
    }))
}
