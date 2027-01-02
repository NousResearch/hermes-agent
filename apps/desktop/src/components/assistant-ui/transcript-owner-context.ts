import { createContext } from 'react'

/** The exact machine and profile a message's settings belong to. */
export interface TranscriptOwner {
  connectionId: string
  profile: string
}

/** The owner of text drawn outside a chat (`MessageTextContent`): its writer, or null when that is not
 *  certain. Undefined inside a chat, whose own session answers. */
export const TranscriptOwnerContext = createContext<null | TranscriptOwner | undefined>(undefined)
