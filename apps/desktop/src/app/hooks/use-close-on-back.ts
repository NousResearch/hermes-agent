import { useEffect } from 'react'

import { hostHas } from '@/lib/host-capabilities'
import { overlayIsOpen } from '@/lib/keybinds/combo'

interface CloseWatcherGlobal {
  CloseWatcher?: new () => { onclose: (() => void) | null; destroy: () => void }
}

/** On supporting browser hosts, a platform close request dismisses the topmost open layer before chat history changes. */
export function useCloseOnBack(open: boolean, close: () => void): void {
  useEffect(() => {
    const { CloseWatcher } = globalThis as typeof globalThis & CloseWatcherGlobal

    if (!open || !CloseWatcher || !hostHas('browserCloseRequests')) {
      return
    }

    let watcher = new CloseWatcher()
    let disposed = false
    const onClose = () => {
      // Only a menu or dialog above the drawer may take the Escape: with none open, it would reach the
      // chat behind and deny a waiting approval or stop the turn.
      if (!overlayIsOpen()) {
        close()

        return
      }

      const target = document.activeElement ?? document
      const escape = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })
      target.dispatchEvent(escape)

      if (!escape.defaultPrevented) {
        close()
      } else if (!disposed) {
        // CloseWatcher is one-shot. Cleanup destroys its replacement if Escape closed this drawer.
        watcher = new CloseWatcher()
        watcher.onclose = onClose
      }
    }
    watcher.onclose = onClose

    return () => {
      disposed = true
      watcher.destroy()
    }
  }, [open, close])
}
