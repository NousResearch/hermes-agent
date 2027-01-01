import { contributionById, registry } from '@/contrib/registry'
import { $portalShell } from '@/store/shell-variant'

import { isNarrowViewport } from './store-narrow-viewport'

/** True while the redesign's narrow window shows this pane only in the sheet. Showing it there leaves the
 *  docked layout as the user saved it: no folded side opens and no minimized zone is restored. */
export function showsInSheet(paneId: string): boolean {
  const data = contributionById(registry.getArea('panes'), paneId)?.data as undefined | { collapsible?: boolean }

  return data?.collapsible === true && $portalShell.get() && isNarrowViewport()
}
