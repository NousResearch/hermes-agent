import { useStore } from '@nanostores/react'

import { useSessionView } from '@/app/chat/session-view'
import { absolutizeMediaPath } from '@/lib/media'

/** A media path as the chat that wrote it means it: a relative one resolves in that chat's folder.
 *  A stored chat still opening has no folder yet, and the main view's `$cwd` is then the previous
 *  chat's, where the same name can be a different file: the path stays relative until it is known. */
export function useSessionMediaPath(path: string): string {
  const view = useSessionView()
  const cwd = useStore(view.$cwd)
  const storedId = useStore(view.$storedId)
  const paintedId = useStore(view.$transcriptStoredId)

  return absolutizeMediaPath(path, storedId && !paintedId ? null : cwd)
}
