import { _sessionOwnerResolver } from '@/api/client'
import { isLoopbackPreviewUrl } from '@/lib/local-preview'
import { isRemoteGateway } from '@/lib/media'
import { forwardedPageUrl, originalPageUrl, rememberForward } from '@/lib/preview-origin'
import type { PreviewTab, PreviewTarget } from '@/store/preview'
import { $connection } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'

interface Machine {
  connectionId: string
  profile?: string
}

/** Where an address was written: a chat (stored or runtime id), a gateway (a terminal tab's), or
 *  null for the window's own. */
export type AddressSource = Machine | null | string

/** The gateway a chat runs on, also when it is the one ambient requests go to (they follow the
 *  focused chat); undefined while none is recorded for it. */
function chatRoute(id: string): Machine | undefined {
  const owner = _sessionOwnerResolver?.(id)
  const route = typeof owner === 'object' ? owner : null
  const connectionId = String(route?.connectionId ?? '').trim()
  const profile = String(route?.targetProfile || route?.profile || '').trim()

  return connectionId ? { connectionId, ...(profile ? { profile } : {}) } : undefined
}

const machineOf = (from: AddressSource): Machine | null | undefined =>
  typeof from === 'string' ? chatRoute(from) : from

/** The machine an address from `from` means: undefined for this computer, null for the window's own
 *  remote gateway (main knows its route), else the gateway it was written on. */
function remoteMachine(from: AddressSource): Machine | null | undefined {
  const machine = machineOf(from)

  if (machine) {
    return machine.connectionId === 'local' ? undefined : machine
  }

  return isRemoteGateway() ? null : undefined
}

/** Whose localhost the address of `tab` means: the machine its link came from, else its chat's, else
 *  the one it was opened for (at app start that is all that is known). */
export function tabAddressSource(tab?: Pick<PreviewTab, 'connectionId' | 'sessionId' | 'target'>): Machine | null {
  const chat = tab?.sessionId ? chatRoute(tab.sessionId) : undefined

  return tab?.target.machine ?? chat ?? (tab?.connectionId ? { connectionId: tab.connectionId } : null)
}

/**
 * Make a URL loadable from THIS machine before the pane tries it.
 *
 * A gateway's localhost is not ours. When Hermes runs over SSH, main can borrow
 * the live transport to put that port on ours; every other shape comes back
 * untouched. Resolving it here — rather than letting the pane fail and explain —
 * is the difference between "open localhost:5173" working and a dead end.
 *
 * Never throws and never blocks an open: a local gateway, a missing bridge, a
 * remote with no tunnel to borrow, or a failed forward all return the original,
 * and the pane's own load error explains an address it still can't reach.
 */
export async function reachablePreviewUrl(url: string, from: AddressSource = null): Promise<string> {
  const machine = remoteMachine(from)

  if (!url || machine === undefined) {
    return url
  }

  try {
    // The field shows the forwarded address; opened again, it must not be forwarded twice.
    const asked = originalPageUrl(url)
    const reached = (await window.hermesDesktop?.reachPreviewUrl?.(asked, ...(machine ? [machine] : []))) || url

    rememberForward(asked, reached)

    return reached
  } catch {
    // An older Electron main has no such handler; the URL is no worse for it.
    return url
  }
}

/** True when `url` is a remote machine's own localhost, which no forward shows yet.
 *  A saved tab keeps that address, never the temporary port it was shown on.
 *  `from` is the tab's machine (`tabAddressSource`). */
export function needsForward(url: string, from: Machine | null = null): boolean {
  if (!isLoopbackPreviewUrl(url) || originalPageUrl(url) !== url) {
    return false
  }

  return remoteMachine(from) !== undefined || (!from && forwardedPageUrl(url) !== url)
}

/** Point a new guest at `url`, through a forward when it needs one. The guest has
 *  no address until then: the same port on this computer is another page. Aborting
 *  `stopped` in the meantime leaves it blank: without any address it never attaches,
 *  and could not be sent anywhere later. `machine` is the tab's, or its connection id. */
export function startGuestAt(
  guest: HTMLElement,
  url: string,
  machine?: Machine | null | string,
  stopped?: AbortSignal
): void {
  const from = (typeof machine === 'string' ? { connectionId: machine } : machine) || null

  if (!needsForward(url, from)) {
    guest.setAttribute('src', url)

    return
  }

  const forwarded = forwardedPageUrl(url)

  // A popped-out Browser has no connection of its own; it was handed the forward its page is on.
  if (!$connection.get() && forwarded !== url) {
    guest.setAttribute('src', forwarded)

    return
  }

  stopped?.addEventListener('abort', () => guest.hasAttribute('src') || guest.setAttribute('src', 'about:blank'))

  const start = async () => {
    const reached = await reachablePreviewUrl(url, from)

    if (guest.isConnected && !stopped?.aborted) {
      // This window may not be on that machine's connection; the one that opened it was.
      guest.setAttribute('src', reached === url && !from ? forwardedPageUrl(url) : reached)
    }
  }

  if ($connection.get()) {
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

/** `target` as the user picked it at `from` (the chat in front unless given). Its tab belongs to the chat
 *  in front, so a localhost address from somewhere else has to say whose it is. */
export function targetFrom(target: PreviewTarget, from?: AddressSource): PreviewTarget {
  if (from === undefined || target.kind !== 'url' || !isLoopbackPreviewUrl(target.url)) {
    return target
  }

  const windowId = $connection.get()?.connectionId
  const machine = machineOf(from) ?? (windowId ? { connectionId: windowId } : undefined)

  return machine && machine.connectionId !== machineOf($focusedStoredSessionId.get())?.connectionId
    ? { ...target, machine }
    : target
}
