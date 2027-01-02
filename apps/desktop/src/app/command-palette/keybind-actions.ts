import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import type { Translations } from '@/i18n'
import { type IconComponent, Keyboard } from '@/lib/icons'
import { $offeredKeybindActions, contributedKeybindHandler, type KeybindActionMeta } from '@/lib/keybinds/actions'
import { runBuiltinAction } from '@/lib/keybinds/plugin-actions'
import { closeSwitcher, switcherActive } from '@/store/session-switcher'

// Commands that mean nothing as a search result: the palette's own opener, the find bar's stepping
// keys, the Agents page's own chord (Create agent does the same from anywhere), and the numbered
// slots, whose chats, tabs and agents are reached here by name.
const CHORD_ONLY =
  /^(nav\.commandPalette|agents\.new|view\.find(Next|Previous)|(session\.slot|view\.tabSlot|profile\.switch)\.\d+)$/

export interface KeybindActionPaletteRow {
  action: string
  afterClose: true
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
    .filter(action => !existing.has(action.id) && !CHORD_ONLY.test(action.id))
    .map(action => ({
      action: action.id,
      afterClose: true,
      icon: Keyboard,
      id: `keybind-${action.id}`,
      keywords: [t.keybinds.title, t.keybinds.categories[action.category], 'shortcut', 'keybind'],
      label: action.label ?? labels[action.id] ?? action.id,
      run: () => {
        if (!runBuiltinAction(action.id)) {
          contributedKeybindHandler(action.id)?.()
        }

        // No key is held here, so no key-up would ever dismiss the switcher a session step arms.
        if (switcherActive()) {
          closeSwitcher()
        }
      }
    }))
}

interface ActionItem {
  action?: string
  keywords?: string[]
}

/** The root groups with every action also findable by its Keyboard Shortcuts name ("Open settings"
 *  for Settings), and rows for the actions they don't cover. The rows are for typed searches only,
 *  so the empty palette doesn't grow a second catalog. */
export function useKeybindActionRows<Item extends ActionItem, Group extends { items: Item[] }>(
  groups: readonly Group[],
  t: Translations
): { keybindRows: KeybindActionPaletteRow[]; namedGroups: Group[] } {
  const offered = useStore($offeredKeybindActions)

  return useMemo(() => {
    const labels: Record<string, string | undefined> = t.keybinds.actions
    const existing = new Set(groups.flatMap(group => group.items.flatMap(item => (item.action ? [item.action] : []))))

    const named = (item: Item): Item => {
      const label = item.action && labels[item.action]

      return label ? { ...item, keywords: [...(item.keywords ?? []), label] } : item
    }

    return {
      keybindRows: keybindActionRows(offered, t, existing),
      namedGroups: groups.map(group => ({ ...group, items: group.items.map(named) }))
    }
  }, [groups, offered, t])
}
