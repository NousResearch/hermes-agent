/** What of a preview tab is saved, and how a saved list is read back. `preview.ts` owns the list itself. */

import { shownPageUrl } from './browser-pages'
import type { PreviewTab, PreviewTarget } from './preview'

function isPreviewTarget(value: unknown): value is PreviewTarget {
  if (!value || typeof value !== 'object') {
    return false
  }

  const r = value as Record<string, unknown>

  return (
    (r.kind === 'artifact' || r.kind === 'file' || r.kind === 'url') &&
    typeof r.label === 'string' &&
    typeof r.source === 'string' &&
    typeof r.url === 'string'
  )
}

// Artifact tabs are never written (their registry is memory-only), so a
// restored artifact row is stale storage — drop it rather than reviving a tab
// with nothing behind it.
function isPreviewTab(value: unknown): value is PreviewTab {
  if (!value || typeof value !== 'object') {
    return false
  }

  const r = value as Record<string, unknown>

  return typeof r.id === 'string' && (r.id.startsWith('file:') || r.id.startsWith('url:')) && isPreviewTarget(r.target)
}

function isPdfFileTarget(target: PreviewTarget): boolean {
  if (target.kind !== 'file') {
    return false
  }

  if (target.mimeType?.toLowerCase() === 'application/pdf') {
    return true
  }

  if ([target.path, target.source].some(value => (value ? /\.pdf$/i.test(value) : false))) {
    return true
  }

  try {
    return /\.pdf$/i.test(new URL(target.url).pathname)
  } catch {
    return false
  }
}

export function parseTabList(parsed: unknown): PreviewTab[] {
  const pdfUpgraded = (Array.isArray(parsed) ? parsed.filter(isPreviewTab) : [])
    .map(tab =>
      isPdfFileTarget(tab.target) && tab.target.previewKind === 'binary'
        ? { ...tab, target: { ...tab.target, previewKind: 'pdf' as const } }
        : tab
    )
    // Drop tombstoned file tabs (a previous session confirmed the file is
    // gone). Keeping them would re-probe a known-dead path on every boot.
    .filter(tab => !tab.target.missing)

  // Legacy rows (written before session scoping) have no owner and no way to
  // recover one — keep them as workspace-pinned rather than dropping them or
  // dumping every stale tab into one chat. Ids are kept verbatim: a Browser's
  // minted id is how the pop-out window finds its tab (#119850).
  return pdfUpgraded.map(tab =>
    tab.sessionId !== undefined || tab.pinned !== undefined ? tab : { ...tab, pinned: true }
  )
}

/** Inline bytes are not restorable. Strip them from images, and skip remote
 *  HTML and artifact tabs that cannot render without their in-memory payload. */
export function persistableTabs(tabs: PreviewTab[]): PreviewTab[] {
  return tabs
    .filter(
      ({ target }) =>
        target.kind !== 'artifact' && !target.transient && !(target.previewKind === 'html' && target.dataUrl)
    )
    .map(tab => (tab.target.kind === 'url' ? { ...tab, target: { ...tab.target, url: shownPageUrl(tab) } } : tab))
}
