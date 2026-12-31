import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { $activeConnectionId } from '@/store/connections'
import { ownerKeyOf } from '@/store/item-index'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { isTextFileItem, scanTextFiles, type TextHit, type TextScanProgress } from './library-text-search'

/** The hits named by the records the list holds now, on the machine and profile each was found on: a
 *  background refresh replaces those records, and a hit whose owner no longer lists the file is
 *  dropped so it cannot be pinned on another machine or profile the copied chat shares its id with. */
export function hitsOnTheirMachines(hits: readonly TextHit[], chats: Record<string, IndexedChat>): TextHit[] {
  const byOwner = new Map<string, ArtifactRecord>()

  for (const chat of Object.values(chats)) {
    for (const item of chat.items) {
      byOwner.set(`${chat.connectionId ?? ''}\n${chat.profile}\n${item.id}`, item)
    }
  }

  return hits.flatMap(hit => {
    const item = byOwner.get(`${hit.machine}\n${hit.profile}\n${hit.item.id}`)

    return item ? [{ ...hit, item }] : []
  })
}

interface TextScan extends TextScanProgress {
  owner: string
  phrase: string
  /** The Library filters whose files this search read. */
  scope: string
  status: 'done' | 'running' | 'stopped'
  /** Text files the Library listed when the search began. */
  total: number
}

export interface LibraryTextSearch {
  phrase: string
  /** Text files a search would look through. */
  available: number
  /** The search for the current phrase and machine; null until the user asks for one. */
  scan: null | TextScan
  start: () => void
  stop: () => void
  /** Drop the results (the user asked for a fresh list). */
  clear: () => void
}

/** Search inside the listed text files, only when `start` is called. Results live in memory and
 *  belong to the phrase, machine and filters they were asked for: changing any stops and hides them. */
export function useLibraryTextSearch(
  items: readonly ArtifactRecord[],
  chats: Record<string, IndexedChat>,
  phrase: string,
  scope = ''
): LibraryTextSearch {
  const owner = ownerKeyOf(useStore($activeConnectionId))
  const [scan, setScan] = useState<null | TextScan>(null)
  const running = useRef<AbortController | null>(null)
  const files = useMemo(() => items.filter(isTextFileItem), [items])

  // Leaving the phrase, the machine, the filters or the page ends the search for good: coming back
  // offers a new one over what the list holds now.
  useEffect(
    () => () => {
      running.current?.abort()
      setScan(null)
    },
    [owner, phrase, scope]
  )

  // A chat on this computer is read through the window's connection, so stop as that changes,
  // before the next render.
  useEffect(() => $activeConnectionId.listen(() => running.current?.abort()), [])

  const current = scan && scan.owner === owner && scan.phrase === phrase && scan.scope === scope ? scan : null

  const visible = useMemo(() => {
    const listed = new Set(items.map(item => item.id))

    return (
      current && {
        ...current,
        hits: hitsOnTheirMachines(current.hits, chats).filter(hit => listed.has(hit.item.id))
      }
    )
  }, [chats, current, items])

  const start = () => {
    running.current?.abort()
    const controller = new AbortController()
    running.current = controller
    const base: TextScan = {
      done: 0,
      hits: [],
      owner,
      phrase,
      problems: [],
      scope,
      status: 'running',
      total: files.length
    }
    setScan(base)
    void scanTextFiles({
      chats,
      files,
      onProgress: progress => setScan({ ...base, ...progress }),
      phrase,
      signal: controller.signal
    }).then(() => {
      if (!controller.signal.aborted) {
        setScan(last => last && { ...last, status: 'done' })
      }
    })
  }

  const stop = () => {
    running.current?.abort()
    setScan(last => last && { ...last, status: 'stopped' })
  }

  const clear = () => {
    running.current?.abort()
    setScan(null)
  }

  return { available: files.length, clear, phrase, scan: visible, start, stop }
}
