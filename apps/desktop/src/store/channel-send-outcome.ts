import { atom } from 'nanostores'

import type { ChannelSendOutcome } from '@/lib/channel-reply-hint'

/** The last send's outcome per stored session, for the composer's channel line. In memory only:
 *  a reload starts from the owning gateway's default answer again. */
export const $channelSendOutcome = atom<Record<string, ChannelSendOutcome>>({})

export function noteChannelSendOutcome(storedId: null | string | undefined, outcome: ChannelSendOutcome | null): void {
  if (!storedId) {
    return
  }

  const current = $channelSendOutcome.get()

  if ((current[storedId] ?? null) === outcome) {
    return
  }

  const { [storedId]: _dropped, ...rest } = current

  $channelSendOutcome.set(outcome ? { ...rest, [storedId]: outcome } : rest)
}
