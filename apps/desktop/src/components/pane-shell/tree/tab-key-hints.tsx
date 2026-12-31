import { useStore } from '@nanostores/react'
import { type ReactNode } from 'react'

import { $registryVersion } from '@/contrib/registry'
import { dispatchableActions } from '@/lib/keybinds/composer-owned'
import { $comboIndex } from '@/store/keybinds'

import { $layoutEditMode } from '../edit-mode'

import { $activeTreeGroup, $collapsedTreeSides, $hiddenTreePanes, $hoveredTreeGroup, $layoutTree } from './store'
import { $heldTabModifier } from './tab-key-hint-state'
import { treeTabSlotTarget } from './tab-zone-target'

/** Subscribe in the tiny lead, not the pane/transcript subtree. */
export function TabKeyHint({ children, groupId, slot }: { children: ReactNode; groupId: string; slot: number }) {
  const held = useStore($heldTabModifier)

  return (
    <span className="relative flex shrink-0 items-center">
      {held && <HeldTabKeyHint groupId={groupId} slot={slot} />}
      <span className="tab-key-hint-icon flex items-center">{children}</span>
    </span>
  )
}

function HeldTabKeyHint({ groupId, slot }: { groupId: string; slot: number }) {
  useStore($activeTreeGroup)
  useStore($hoveredTreeGroup)
  useStore($layoutTree)
  useStore($hiddenTreePanes)
  useStore($collapsedTreeSides)
  useStore($layoutEditMode)
  useStore($registryVersion)
  const bindings = useStore($comboIndex)

  if (
    slot > 9 ||
    dispatchableActions(bindings.get(`mod+${slot}`) ?? [], false)[0] !== `view.tabSlot.${slot}` ||
    treeTabSlotTarget()?.id !== groupId
  ) {
    return null
  }

  return (
    <span
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 flex items-center justify-center text-[0.625rem] font-semibold leading-none tabular-nums text-(--ui-text-secondary)"
      data-tab-key-hint={slot}
    >
      {slot}
    </span>
  )
}
