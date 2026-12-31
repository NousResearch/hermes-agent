import { contributionById, registry } from '@/contrib/registry'

import { findGroupOfPane, type LayoutNode } from './model'
import { paneIntent, paneOpener } from './pane-handlers'
import { paneChrome } from './renderer/track-model'

/** The zone of `next` that must open on `front`, the chat the user sees. A preset names only the main
 *  chat, which would otherwise cover it, even with a chat of another machine (#169656). Null when the
 *  layout shows a tool over the main chat; one it leaves closed, or that stays hidden, covers
 *  nothing. A narrow window, which folds tools away for now, changes nothing here. */
export function zoneKeepingFront(
  next: LayoutNode,
  front: null | string | undefined,
  resting: readonly string[],
  hidden: ReadonlySet<string>
): null | string {
  const zone = front ? findGroupOfPane(next, front) : null

  if (!zone) {
    return null
  }

  const { active, panes } = zone
  const tool = contributionById(registry.getArea('panes'), active)

  const staysClosed =
    resting.includes(active) || (hidden.has(active) && (!paneOpener(active) || Boolean(paneIntent(active)?.())))

  const toolInFront = tool && !staysClosed && paneChrome(tool).placement !== 'main'

  return toolInFront && panes.includes('workspace') ? null : zone.id
}
