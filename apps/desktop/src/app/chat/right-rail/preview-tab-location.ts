import { type RefObject, useEffect } from 'react'

import { $browserPages } from '@/store/browser-pages'
import { commitBrowserTabLocation, type PreviewTarget } from '@/store/preview'

/** Hand the live address to storage when this guest is about to go away
 *  (pop-out, dock-back, tab close). The other renderer builds from
 *  `target.url`; without this it would reopen the tab's original page. */
export function useKeptTabLocation(
  target: PreviewTarget,
  tabId: string | undefined,
  liveUrlRef: RefObject<string>
): void {
  useEffect(() => {
    if (target.kind !== 'url' || !tabId) {
      return
    }

    const persist = () => {
      const page = $browserPages.get()[tabId]
      commitBrowserTabLocation(tabId, page?.url || liveUrlRef.current, page?.title)
    }

    window.addEventListener('pagehide', persist)

    return () => {
      window.removeEventListener('pagehide', persist)
      persist()
    }
  }, [liveUrlRef, tabId, target.kind])
}
