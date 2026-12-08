/** The DOM id of the Simple-mode band slot a zone's chat chip portals into.
 *  Keyed by layout group: each split zone owns exactly one band. */
export function simpleChatChipHostId(groupId: string): string {
  return `portal-simple-chip-host-${groupId}`
}

export const SIMPLE_CHAT_CHIP_HOST_SLOT = 'portal-simple-chip-host'
