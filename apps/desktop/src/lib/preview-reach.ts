import { isRemoteGateway } from '@/lib/media'
import { originalPageUrl, rememberForward } from '@/lib/preview-origin'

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
