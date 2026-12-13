import { $portalShell } from '@/store/shell-variant'

import type { GroupNode } from '../model'
import { $layoutTree, collapseTreePane, independentToolZone } from '../store'

import { paneChrome, resolveCssPx, type TrackContext } from './track-model'

/** Minimize and deep divider drags share the same fold. Only a sidebar should
 *  run its tools' hide callbacks; a detached tool still needs its restore rail. */
export function dragFoldOf(
  zone: GroupNode | null,
  paneIds: readonly string[],
  paneFor: TrackContext['paneFor'],
  container: HTMLElement,
  horizontal: boolean
): null | { below: number; collapse: () => void } {
  if (!horizontal || !zone || !paneIds.length) {
    return null
  }

  const chromes = paneIds.map(id => paneChrome(paneFor(id)))
  if (chromes.some(c => !c.dragCollapseBelow || !c.onDragCollapse)) {
    return null
  }

  const below = Math.max(...chromes.map(c => resolveCssPx(container, c.dragCollapseBelow!, true) ?? 0))
  if (below <= 0) {
    return null
  }

  if ($portalShell.get() && independentToolZone($layoutTree.get(), zone)) {
    const active = paneIds.includes(zone.active) ? zone.active : paneIds[0]
    return { below, collapse: () => collapseTreePane(active) }
  }

  const collapses = new Set(chromes.map(c => c.onDragCollapse!))
  return { below, collapse: () => collapses.forEach(collapse => collapse()) }
}
