import { atom } from 'nanostores'

/** The delegation the reader last asked to see in the side panel. A new object per request, so asking
 *  again for the same one brings it back into view. */
export const $shownDelegation = atom<{ toolCallId: string } | null>(null)

export const delegationDisclosureId = (toolCallId: string | undefined) => `delegate-card:${toolCallId ?? ''}`
