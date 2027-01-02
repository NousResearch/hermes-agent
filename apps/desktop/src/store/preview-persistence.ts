/** What of a preview tab is saved, and how a saved list is read back. `preview.ts` owns the list itself. */

import { forwardedPageUrl, originalPageUrl, rememberForward } from '@/lib/preview-origin'
import { readJson, writeKey } from '@/lib/storage'

import { $browserPages, addressToSave, shownPageUrl } from './browser-pages'
import type { PreviewTab, PreviewTarget } from './preview'
import { isBrowserWindow } from './windows'

export const TABS_STORAGE_KEY = 'hermes.desktop.previewTabs.v2'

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

function restoreFilePreview(tab: PreviewTab): PreviewTab {
  const { target } = tab
  if (target.kind !== 'file' || (target.previewKind !== 'binary' && target.previewKind !== 'text')) {
    return tab
  }

  const mime = target.mimeType?.toLowerCase()
  let pathname: string | undefined
  try {
    pathname = new URL(target.url).pathname
  } catch {
    // Relative file references still have a path or source.
  }
  if (
    target.previewKind === 'binary' &&
    (mime === 'application/pdf' || [target.path, target.source, pathname].some(path => path && /\.pdf$/i.test(path)))
  ) {
    return { ...tab, target: { ...target, previewKind: 'pdf' } }
  }

  // A rename can leave the original relative source behind.
  if (mime === 'audio/midi' || mime === 'audio/x-midi' || /\.midi?$/i.test(target.path || pathname || target.source)) {
    return { ...tab, target: { ...target, previewKind: 'midi' } }
  }

  return tab
}

export function parseTabList(parsed: unknown): PreviewTab[] {
  const upgraded = (Array.isArray(parsed) ? parsed.filter(isPreviewTab) : [])
    .map(takeForward)
    .map(restoreFilePreview)
    // Drop tombstoned file tabs (a previous session confirmed the file is
    // gone). Keeping them would re-probe a known-dead path on every boot.
    .filter(tab => !tab.target.missing)

  // Legacy rows (written before session scoping) have no owner and no way to
  // recover one — keep them as workspace-pinned rather than dropping them or
  // dumping every stale tab into one chat. Ids are kept verbatim: a Browser's
  // minted id is how the pop-out window finds its tab (#119850).
  return upgraded.map(tab =>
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

/** Save the address (and `title`) of one Browser tab into its own stored entry.
 *  The list is read back at this moment and every other entry goes back as it
 *  was: another window can have opened or closed tabs this one never heard of.
 *  A tab that is no longer stored was closed, and stays closed. */
export function savePageAddress(tabId: string, url: string, title?: string): void {
  const stored = readJson<StoredTabs>(TABS_STORAGE_KEY)
  const target = storedBrowserTab(stored, tabId)?.target
  const address = addressToSave(url)

  if (!target || !address || (target.url === address && (!title || target.label === title))) {
    return
  }

  target.url = address
  target.label = title || target.label
  writeKey(TABS_STORAGE_KEY, JSON.stringify(stored))
}

type StoredTabs = Record<string, unknown> | unknown[]

/** A stored tab, with the forward (asked address, live address) its page is on
 *  while it is handed to a pop-out window. */
type StoredTab = PreviewTab & { forward?: [string, string] }

function storedBrowserTab(stored: null | StoredTabs | undefined, tabId: string): StoredTab | undefined {
  if (!stored || typeof stored !== 'object') {
    return undefined
  }

  const lists: unknown[] = Array.isArray(stored) ? [stored] : Object.values(stored)
  const rows = lists.flatMap(list => (Array.isArray(list) ? list : []))

  return rows.filter(isPreviewTab).find(tab => tab.id === tabId && tab.target.kind === 'url')
}

/** Put an open Browser tab where its pop-out window looks for it. Another window's
 *  save can have dropped it from the stored list. Only the user's own pop-out may
 *  add a tab back: `savePageAddress` never does. */
export function savePoppedTab(profile: string, tab: PreviewTab): void {
  const [row] = persistableTabs([tab])

  if (!row) {
    return
  }

  const stored = readJson<StoredTabs>(TABS_STORAGE_KEY) ?? {}
  let entry = storedBrowserTab(stored, tab.id)

  if (!entry) {
    entry = row

    if (Array.isArray(stored)) {
      stored.push(entry)
    } else {
      stored[profile] = [...(Array.isArray(stored[profile]) ? stored[profile] : []), entry]
    }
  }

  const { url } = entry.target
  const shown = $browserPages.get()[tab.id]?.url ?? tab.target.url
  // Two machines can each have this address open: the page's own forward counts.
  const live = originalPageUrl(shown) === url ? shown : forwardedPageUrl(url)

  entry.forward = live === url ? undefined : [url, live]
  writeKey(TABS_STORAGE_KEY, JSON.stringify(stored))
}

/** Take the forward off a stored tab. It is live only for the pop-out it was handed
 *  to, which keeps it across a reload: it has no connection to ask for another. */
function takeForward({ forward, ...tab }: StoredTab): PreviewTab {
  if (isBrowserWindow()) {
    const key = `hermes.desktop.previewForward:${tab.id}`

    try {
      const kept = forward ?? (JSON.parse(window.sessionStorage.getItem(key) ?? 'null') as null | [string, string])

      if (kept) {
        rememberForward(...kept)
        window.sessionStorage.setItem(key, JSON.stringify(kept))
      }
    } catch {
      // The page then shows its own load error.
    }
  }

  return tab
}

/** A crash loses at most this much of where a page went. */
const SAVE_EVERY_MS = 500

/** Save each page's address as it moves, not when its pane unmounts: that write
 *  can be missed. A page that moves many times a second is saved once per
 *  `SAVE_EVERY_MS`, and at once when the window hides or closes. */
export function watchPageAddresses(): void {
  const moved = new Set<string>()
  let timer: null | ReturnType<typeof setTimeout> = null

  const save = () => {
    if (timer !== null) {
      clearTimeout(timer)
      timer = null
    }

    for (const id of moved) {
      const page = $browserPages.get()[id]

      if (page) {
        savePageAddress(id, page.url)
      }
    }

    moved.clear()
  }

  $browserPages.listen((pages, before) => {
    for (const id of Object.keys(pages)) {
      if (pages[id].url !== before[id]?.url) {
        moved.add(id)
        timer ??= setTimeout(save, SAVE_EVERY_MS)
      }
    }
  })

  if (typeof window !== 'undefined') {
    window.addEventListener('pagehide', save)
    window.document.addEventListener('visibilitychange', () => window.document.hidden && save())
  }
}
