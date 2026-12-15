import { atom } from 'nanostores'

/** The DOM id of the Simple-mode band slot a zone's chat chip portals into.
 *  Keyed by layout group: each split zone owns exactly one band. */
export function simpleChatChipHostId(groupId: string): string {
  return `portal-simple-chip-host-${groupId}`
}

export const SIMPLE_CHAT_CHIP_HOST_SLOT = 'portal-simple-chip-host'

/** The band slots on screen, by id. A band publishes its own slot, so its chip follows the band
 *  coming and going without watching the whole document for it. */
export const $simpleChatChipHosts = atom<Readonly<Record<string, HTMLElement>>>({})

/** Publish a mounted band slot; the returned cleanup withdraws it (unless a newer one took the id). */
export function publishSimpleChatChipHost(id: string, host: HTMLElement): () => void {
  $simpleChatChipHosts.set({ ...$simpleChatChipHosts.get(), [id]: host })

  return () => {
    const { [id]: current, ...rest } = $simpleChatChipHosts.get()

    if (current === host) {
      $simpleChatChipHosts.set(rest)
    }
  }
}
