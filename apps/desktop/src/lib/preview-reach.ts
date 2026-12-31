import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { isLoopbackPreviewUrl } from '@/lib/local-preview'
import { isRemoteGateway } from '@/lib/media'
import { forwardedPageUrl, originalPageUrl, rememberForward } from '@/lib/preview-origin'
import { $connection } from '@/store/session'

/**
 * Make a URL loadable from THIS machine before the pane tries it.
 *
 * Against a remote gateway the agent's `localhost:5173` names the gateway's
 * loopback, not ours. Main owns the answer — it knows whether an SSH transport
 * is behind this connection and can open a forward through it — so the
 * renderer asks rather than guessing.
 *
 * Always resolves to a usable URL. A local gateway, a non-loopback host, a
 * remote with no tunnel to borrow, or a failed forward all return the original,
 * and the pane's own load error explains an address it still can't reach.
 */
export async function reachablePreviewUrl(url: string): Promise<string> {
  if (!url || !isRemoteGateway()) {
    return url
  }

  try {
    // The field shows the forwarded address; opened again, it must not be forwarded twice.
    const asked = originalPageUrl(url)
    const reached = (await window.hermesDesktop?.reachPreviewUrl?.(asked)) || url

    rememberForward(asked, reached)

    return reached
  } catch {
    // An older Electron main has no such handler; the URL is no worse for it.
    return url
  }
}

/** True when `url` is a remote machine's own localhost, which no forward shows yet.
 *  A saved tab keeps that address, never the temporary port it was shown on.
 *  `machine` is the tab's connection id: at app start it is all that is known. */
export function needsForward(url: string, machine?: string): boolean {
  if (!isLoopbackPreviewUrl(url) || originalPageUrl(url) !== url) {
    return false
  }

  const connected = $connection.get() ? isRemoteGateway() : Boolean(machine) && machine !== LOCAL_CONNECTION_ID

  return connected || forwardedPageUrl(url) !== url
}

/** Point a new guest at `url`, through a forward when it needs one. The guest has
 *  no address until then: the same port on this computer is another page. Aborting
 *  `stopped` in the meantime leaves it blank: without any address it never attaches,
 *  and could not be sent anywhere later. */
export function startGuestAt(guest: HTMLElement, url: string, machine?: string, stopped?: AbortSignal): void {
  if (!needsForward(url, machine)) {
    guest.setAttribute('src', url)

    return
  }

  stopped?.addEventListener('abort', () => guest.hasAttribute('src') || guest.setAttribute('src', 'about:blank'))

  const start = async () => {
    const reached = await reachablePreviewUrl(url)

    if (guest.isConnected && !stopped?.aborted) {
      // This window may not be on that machine's connection; the one that opened it was.
      guest.setAttribute('src', reached === url ? forwardedPageUrl(url) : reached)
    }
  }

  if ($connection.get() || forwardedPageUrl(url) !== url) {
    void start()

    return
  }

  const stop = $connection.listen(connection => {
    if (connection) {
      stop()
      void start()
    }
  })
}
