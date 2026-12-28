import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { type FileOrigin, findLocalFile, type LocalFile } from '@/lib/local-file'
import { $connection } from '@/store/session'

/** The chat a transcript file belongs to: its agent's machine, folder and tool calls. */
export function useTranscriptOrigin(): FileOrigin {
  const view = useSessionView()
  const { connectionId } = useComposerScope()
  const cwd = useStore(view.$cwd)
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)

  return useMemo(
    () => ({ connectionId, cwd, messages: () => view.$messages.get(), sessionId: storedId || runtimeId }),
    [connectionId, cwd, runtimeId, storedId, view]
  )
}

/** `path` as a file on this computer, or null while unknown and when it is not here (`lib/local-file.ts`). */
export function useLocalFile(path: string, origin: FileOrigin): LocalFile | null {
  const view = useSessionView()
  // A turn that ends may have just moved or written the file.
  const busy = useStore(view.$busy)
  const connection = useStore($connection)
  const [found, setFound] = useState<{ file: LocalFile | null; path: string }>({ file: null, path })

  useEffect(() => {
    let live = true

    void findLocalFile(path, origin).then(file => {
      if (live) {
        // Most files settle as "not here", which is what they start as: no render for that.
        setFound(current => (!file && !current.file && current.path === path ? current : { file, path }))
      }
    })

    return () => {
      live = false
    }
  }, [busy, connection, origin, path])

  return found.path === path ? found.file : null
}
