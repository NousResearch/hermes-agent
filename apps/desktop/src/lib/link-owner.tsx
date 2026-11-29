import { createContext, useContext } from 'react'

import type { SessionOwnerRoute } from '@/store/session-request-router'

/** The chat that rendered a link owns where it opens, including in an unfocused pane.
 *  `isCurrent` says whether that chat is still the one in its pane when an async open lands. */
export interface LinkOwner {
  owner: SessionOwnerRoute
  isCurrent: () => boolean
}

const LinkOwnerContext = createContext<LinkOwner | undefined>(undefined)

export const LinkOwnerProvider = LinkOwnerContext.Provider
export const useLinkOwner = () => useContext(LinkOwnerContext)
