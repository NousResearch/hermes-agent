import type { Translations } from '@/i18n'
import { type IconComponent, SlidersHorizontal } from '@/lib/icons'
import { type InterfaceMode, selectInterfaceMode } from '@/store/interface-mode'

/** A ⌘K row that names the mode it switches TO, not a state to toggle off. */
export interface InterfaceModePaletteRow {
  action: string
  detail: string
  detailVariant: 'state'
  icon: IconComponent
  id: string
  keepOpen: true
  keywords: string[]
  label: string
  run: () => void
}

const KEYWORDS = [
  'advanced',
  'advanced mode',
  'simple',
  'simple mode',
  'turn on simple mode',
  'turn off simple mode',
  'switch to advanced mode',
  'switch to simple mode',
  'developer',
  'engineer',
  'tabs',
  'panels',
  'layout',
  'interface mode',
  'focus',
  'minimal'
]

/**
 * The palette's interface-mode command. The label is the action ("Switch to Advanced mode"),
 * never a bare setting name with an on/off note that reads backwards: in Simple mode the row
 * offers Advanced, and vice versa. Both mode names stay searchable in either mode.
 */
export function interfaceModePaletteRow(mode: InterfaceMode, t: Translations): InterfaceModePaletteRow {
  const target: InterfaceMode = mode === 'simple' ? 'advanced' : 'simple'

  return {
    action: 'view.toggleSimpleMode',
    detail: mode === 'simple' ? t.interfaceMode.actions.currentlySimple : t.interfaceMode.actions.currentlyAdvanced,
    detailVariant: 'state',
    icon: SlidersHorizontal,
    id: 'view-interface-mode',
    keepOpen: true,
    keywords: [
      ...KEYWORDS,
      t.interfaceMode.title,
      t.interfaceMode.simple.label,
      t.interfaceMode.advanced.label,
      t.interfaceMode.actions.switchToSimple,
      t.interfaceMode.actions.switchToAdvanced
    ],
    label: mode === 'simple' ? t.interfaceMode.actions.switchToAdvanced : t.interfaceMode.actions.switchToSimple,
    run: () => selectInterfaceMode(target)
  }
}
