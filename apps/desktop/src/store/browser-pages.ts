import { atom } from 'nanostores'

import { originalPageUrl } from '@/lib/preview-origin'

import type { PreviewTarget } from './preview'

export interface BrowserPage {
  title: string
  url: string
}

/** The page a new Browser tab opens on. */
export const blankPage = (): PreviewTarget => ({ kind: 'url', label: 'Browser', source: 'about:blank', url: 'about:blank' })

/**
 * What each Browser tab is SHOWING right now, as opposed to the target it was
 * opened with. Kept out of the target on purpose: the pane builds its guest
 * from `target.url`, so folding navigation back in would tear the webview down
 * and lose the history behind it. Memory-only — a restored tab reports again
 * on its first load.
 */
export const $browserPages = atom<Record<string, BrowserPage>>({})

export function noteBrowserPage(tabId: string, page: BrowserPage) {
  const current = $browserPages.get()[tabId]

  if (current?.title === page.title && current.url === page.url) {
    return
  }

  $browserPages.set({ ...$browserPages.get(), [tabId]: page })
}

/** The site icon of each tab's page, as a `data:` address (electron/preview-page-icon.ts). */
export const $browserPageIcons = atom<Record<string, string>>({})

export function noteBrowserPageIcon(tabId: string, icon: null | string) {
  const { [tabId]: current, ...rest } = $browserPageIcons.get()

  if ((current ?? null) !== icon) {
    $browserPageIcons.set(icon ? { ...rest, [tabId]: icon } : rest)
  }
}

/** The tab is gone, whoever closed it. */
export function forgetBrowserPage(tabId: string) {
  forgetShownPage(tabId)
  noteBrowserPageIcon(tabId, null)
}

function forgetShownPage(tabId: string) {
  const { [tabId]: gone, ...rest } = $browserPages.get()

  if (gone) {
    $browserPages.set(rest)
  }
}

/** The address to save for a Browser tab: the page it is showing, else the one it was opened with. */
export function shownPageUrl(tab: { id: string; target: { url: string } }): string {
  return addressToSave($browserPages.get()[tab.id]?.url ?? '') ?? originalPageUrl(tab.target.url)
}

/** `url` as a tab may keep it, or null when it is no place to come back to: a
 *  blank or failed page, or a document that lives only in this page's memory. */
export function addressToSave(url: string): null | string {
  return !url || /^(about|blob|chrome-error|data):/i.test(url) ? null : originalPageUrl(url)
}

/** `tab` is being sent to `url`: the page it showed is no longer the address to save for it. */
export function forgetReplacedPage(tab: undefined | { id: string; target: { url: string } }, url: string) {
  if (tab && tab.target.url !== url) {
    forgetShownPage(tab.id)
  }
}
