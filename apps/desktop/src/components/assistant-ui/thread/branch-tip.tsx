import { createContext, useContext } from 'react'

/**
 * The chat's current physical session (transcriptTipSession over the live tail), or null when no
 * stored row names one. After a rotating compression the transcript also shows the ancestor
 * segments' rows; Branch can cut only through the current segment's (branchableAt). Its own
 * context, not the transcript window's: it changes only when the chat rotates, so every reply
 * footer can read it without re-rendering on paging state.
 */
const BranchTipContext = createContext<null | string>(null)

export const BranchTipProvider = BranchTipContext.Provider

export function useBranchTip(): null | string {
  return useContext(BranchTipContext)
}
