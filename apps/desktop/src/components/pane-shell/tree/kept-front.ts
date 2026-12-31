import { contributionById, registry } from '@/contrib/registry'

import { findGroupOfPane, type LayoutNode } from './model'
import { paneIntent, paneOpener } from './pane-handlers'
import { resolveDisplayedGroupPanes } from './renderer/strip-visibility'
import { paneChrome } from './renderer/track-model'
import { isNarrowViewport } from './store-narrow-viewport'

/** The zone of `next` that must open on `front`, the chat the user sees. A preset names only the main
 *  chat, which would otherwise cover it, even with a chat of another machine (#169656). Null when the
 *  layout shows a tool over the main chat; one it leaves closed, or that stays hidden, covers nothing. */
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

  const staysClosed = (id: string) =>
    resting.includes(id) || (hidden.has(id) && (!paneOpener(id) || Boolean(paneIntent(id)?.())))

  const registered = registry.getArea('panes')
  const paneFor = (id: string) => contributionById(registered, id)

  const { shown } = resolveDisplayedGroupPanes(zone, {
    hiddenPanes: new Set(zone.panes.filter(staysClosed)),
    narrow: isNarrowViewport(),
    paneFor
  })

  const toolInFront = shown.includes(zone.active) && paneChrome(paneFor(zone.active)).placement !== 'main'

  return toolInFront && zone.panes.includes('workspace') ? null : zone.id
}
