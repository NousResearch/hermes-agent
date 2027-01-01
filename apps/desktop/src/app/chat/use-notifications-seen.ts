import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { usePaneVisible, useSplitVisible } from '@/components/pane-shell/pane-visibility'
import { $expandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { chatsInView } from '@/store/native-notifications'
import { usePortalShell } from '@/store/shell-variant'

/** Closes the OS notifications of the chat this surface shows once the user can see it: its pane is painted
 *  (not a background tab, nor under Settings, another page or an expanded Browser), *loaded* says it shows
 *  this chat and not yet the one before it, and the window has focus. Every chat surface answers for itself,
 *  so an approval waiting in another chat keeps its notification. */
export function useNotificationsSeen(sessionId: null | string, loaded = true): void {
  const paneVisible = usePaneVisible()
  const splitVisible = useSplitVisible()
  const portalShell = usePortalShell()
  const uncovered = useStore($expandedPane) === null
  const painted = loaded && portalShell && paneVisible && splitVisible && uncovered

  useEffect(() => {
    if (!painted || !sessionId) {
      return
    }

    const seen = () => {
      if (!document.hidden && document.hasFocus()) {
        void window.hermesDesktop?.notifySeen?.(sessionId)?.catch(() => undefined)
      }
    }

    chatsInView.add(sessionId)
    seen()
    window.addEventListener('focus', seen)
    document.addEventListener('visibilitychange', seen)

    return () => {
      chatsInView.delete(sessionId)
      window.removeEventListener('focus', seen)
      document.removeEventListener('visibilitychange', seen)
    }
  }, [painted, sessionId])
}
