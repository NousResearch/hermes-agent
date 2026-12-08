/**
 * Command-palette contribution surface — `palette` data contributions become
 * rows in the ⌘K root list, same schema as every other area. Contributions
 * with an `action` id render that action's live keybind as their hotkey hint.
 */

import { useStore } from '@nanostores/react'

import { useContributions } from '@/contrib/react/use-contributions'
import { translateNow } from '@/i18n'
import type { IconComponent } from '@/lib/icons'
import { $offeredKeybindActions, keybindAction, type KeybindActionMeta } from '@/lib/keybinds/actions'

export const PALETTE_AREA = 'palette'

/** Payload of a `palette` data contribution. */
export interface PaletteContribution {
  id: string
  label: string
  /** Keybind action id — its live combo renders as the hotkey hint. */
  action?: string
  icon?: IconComponent
  keywords?: string[]
  run: () => void
  /**
   * Short note after the label — the live state the row acts on. A function
   * because contributions register once at boot while that state keeps moving;
   * the palette re-reads it on open.
   */
  detail?: () => string
  /** `state` when running the row CHANGES what `detail` says. */
  detailVariant?: 'muted' | 'state'
  /** Leave the palette open after running — for rows you may run repeatedly. */
  keepOpen?: boolean
}

/** A row bound to a keybind action this window does not offer (the statusbar toggle in a shell
 *  without a strip) is not offered either; an action outside the keybind catalog always is. */
const actionOffered = (action: string | undefined, offered: readonly KeybindActionMeta[]): boolean =>
  !action || !keybindAction(action) || offered.some(meta => meta.id === action)

/** A contributed palette row with its stable render key. */
export type PaletteContributionRow = PaletteContribution & { key: string }

/** Contributed palette rows, with stable render keys. */
export function usePaletteContributions(): PaletteContributionRow[] {
  const offered = useStore($offeredKeybindActions)

  return useContributions(PALETTE_AREA)
    .map(c => ({ key: `${c.source ?? 'core'}:${c.id}`, ...(c.data as PaletteContribution) }))
    .filter(item => Boolean(item.label && item.run) && actionOffered(item.action, offered))
}

/**
 * A binary setting as one palette row: `Toggle status bar` trailed by the live
 * state. The verb says what the row does, the note says where it stands —
 * neither alone is enough to act on.
 *
 * Rows keep the palette open: flipping a setting is the kind of thing you do
 * two or three of in a row, and the note updating in place is the receipt.
 */
export function paletteToggle(
  spec: Omit<PaletteContribution, 'detail' | 'detailVariant' | 'keepOpen' | 'run'> & {
    get: () => boolean
    set: (enabled: boolean) => void
  }
) {
  const { get, keywords = [], set, ...rest } = spec

  const data: PaletteContribution = {
    ...rest,
    detail: () => translateNow(get() ? 'common.on' : 'common.off').toLowerCase(),
    detailVariant: 'state',
    keepOpen: true,
    keywords: [...keywords, 'on', 'off', 'enable', 'disable'],
    run: () => set(!get())
  }

  return { id: data.id, area: PALETTE_AREA, data }
}
