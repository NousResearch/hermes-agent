import { useStore } from '@nanostores/react'
import { createContext, useContext } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { absolutizeMediaPath } from '@/lib/media'

/** True where message text renders outside its chat (a group room, a Kanban card). The session view
 *  there is the main chat's, whose folder says nothing about these files. */
export const MediaOutsideChatContext = createContext(false)

/** A media path as the chat that wrote it means it: a relative one resolves in that chat's folder.
 *  A stored chat still opening has no folder yet, and the main view's `$cwd` is then the previous
 *  chat's, where the same name can be a different file: the path stays relative until it is known. */
export function useSessionMediaPath(path: string): string {
  const view = useSessionView()
  const cwd = useStore(view.$cwd)
  const storedId = useStore(view.$storedId)
  const paintedId = useStore(view.$transcriptStoredId)
  const outsideChat = useContext(MediaOutsideChatContext)

  return absolutizeMediaPath(path, outsideChat || (storedId && !paintedId) ? null : cwd)
}
