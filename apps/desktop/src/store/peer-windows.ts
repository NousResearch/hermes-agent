// What one window tells the app's other windows about a change it just made or saw. Each window is its
// own renderer with its own stores, so without this the others wait for the gateway's next (throttled)
// notice, and a window that is visible but not focused does not poll at all. Sent after the gateway has
// the change; the gateway stays the truth, and its own notices still arrive.

export type PeerChange =
  /** Chats whose background commands or subagents started or ended. */
  | { ids: string[]; kind: 'live-work' }
  | { connectionId: null | string; kind: 'projects'; profile: string }
  | { connectionId: null | string; id: string; kind: 'read'; profile: string; unread: boolean }

const channel = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel('hermes:peer-windows')

/** Never delivered to the window that sends it. */
export const tellPeers = (change: PeerChange): void => channel?.postMessage(change)

export function onPeerChange<Kind extends PeerChange['kind']>(
  kind: Kind,
  handler: (change: Extract<PeerChange, { kind: Kind }>) => void
): () => void {
  const listener = ({ data }: MessageEvent<PeerChange>) => {
    if (data.kind === kind) {
      handler(data as Extract<PeerChange, { kind: Kind }>)
    }
  }

  channel?.addEventListener('message', listener)

  return () => channel?.removeEventListener('message', listener)
}
