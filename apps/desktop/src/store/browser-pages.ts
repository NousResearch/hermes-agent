import { atom } from 'nanostores'

export interface BrowserPage {
  title: string
  url: string
}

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

export function forgetBrowserPage(tabId: string) {
  const { [tabId]: gone, ...rest } = $browserPages.get()

  if (gone) {
    $browserPages.set(rest)
  }
}

/** The address to save for a Browser tab: the page it is showing, else the one it was opened with. */
export function shownPageUrl(tab: { id: string; target: { url: string } }): string {
  return $browserPages.get()[tab.id]?.url || tab.target.url
}

/** `tab` is being sent to `url`: the page it showed is no longer the address to save for it. */
export function forgetReplacedPage(tab: undefined | { id: string; target: { url: string } }, url: string) {
  if (tab && tab.target.url !== url) {
    forgetBrowserPage(tab.id)
  }
}
