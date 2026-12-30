import { $rightRailActiveTabId } from '@/store/layout'
import { $visiblePreviewTabs, browserTabFor, openPreview, previewInView } from '@/store/preview'

import { previewPageInUse } from './right-rail/preview-page-hold'

type PreviewOpen = Parameters<typeof openPreview>

/** `openPreview` for an agent. A URL navigates the Browser of the chat in front, which the user may have
 *  left behind another tab, or behind a narrow window's closed sheet, with something typed into it: that
 *  page is spared, and the URL gets a tab of its own. The page in view is navigated as before. */
export async function openAgentPreview(
  target: PreviewOpen[0],
  owner: PreviewOpen[1],
  runtimeId?: PreviewOpen[2],
  profile?: PreviewOpen[3],
  connectionId?: PreviewOpen[4],
  pin?: PreviewOpen[5]
): Promise<void> {
  const page = target.kind === 'url' ? browserTabFor($visiblePreviewTabs.get(), $rightRailActiveTabId.get()) : undefined
  const spare = page && !previewInView(page.id) && (await previewPageInUse(page.id)) ? page.id : null

  openPreview(target, owner, runtimeId, profile, connectionId, pin, { spare })
}
