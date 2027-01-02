import type { AwarenessAccount, AwarenessStatusResult, AwarenessWatchSetResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { atom } from 'nanostores'
import { useCallback, useState } from 'react'

import { type ProfileScope, profileScopeKey } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { readableError } from '@/store/notifications'

import type { AccountRow } from '../types'

import { watchStatusQueryKey } from './keys'
import { asConnectorError, connectorOwner, retryWhileConnecting, setAccountWatch, watchStatus } from './rpc'

/** How often an open page re-reads a status that has watched accounts, so a check shows up by itself. */
const WATCH_REFRESH_MS = 30_000

/**
 * Which accounts Hermes watches for the scoped agent. No data (a backend without the method, or a failed
 * first read) means the page shows nothing about watching: this read never raises a notice of its own.
 */
export function useWatchStatus(scope: ProfileScope): AwarenessStatusResult | undefined {
  // The client is passed in: the sheet is also mounted where no provider is.
  return useQuery(
    {
      queryFn: () => watchStatus(scope),
      queryKey: watchStatusQueryKey(scope),
      refetchInterval: query => (query.state.data?.accounts.length ? WATCH_REFRESH_MS : false),
      refetchOnWindowFocus: true,
      retry: retryWhileConnecting,
      staleTime: WATCH_REFRESH_MS
    },
    queryClient
  ).data
}

/** What names an account here; one a reconnect replaced has no account row any more. */
export type WatchedConnection = Pick<AccountRow, 'connection_id' | 'connector'>

export interface WatchNote {
  kind: 'error' | 'warning'
  text: string
}

/** The value each account in a write was asked for. Kept outside the row, so a reopened drawer neither shows
 *  the old value nor sends a second write for the same account. */
const $watchWrites = atom<Readonly<Record<string, boolean>>>({})

function setWrite(key: string, on: boolean | undefined): void {
  const { [key]: _settled, ...rest } = $watchWrites.get()
  $watchWrites.set(on === undefined ? rest : { ...rest, [key]: on })
}

/** The cached status with the saved answer in it, for the moment until the re-read answers. */
function withSaved(
  status: AwarenessStatusResult | undefined,
  account: WatchedConnection,
  saved: AwarenessWatchSetResult
): AwarenessStatusResult | undefined {
  if (!status) {
    return status
  }

  const others = status.accounts.filter(row => row.connection_id !== account.connection_id)

  const added: AwarenessAccount = {
    app: account.connector,
    connection_id: account.connection_id,
    key: saved.key,
    label: saved.label,
    paused: false
  }

  return { ...status, accounts: saved.watching ? [...others, added] : others }
}

export interface AccountWatch {
  note: null | WatchNote
  on: boolean
  pending: boolean
  setOn: (next: boolean) => Promise<void>
  /** The account's status row while it is watched. */
  watched: AwarenessAccount | undefined
}

/** One account's watching: what it is now, and the one write that may be underway for it. */
export function useAccountWatch(
  scope: ProfileScope,
  account: WatchedConnection,
  status: AwarenessStatusResult,
  copy: { failed: string; signInAgain: string }
): AccountWatch {
  const writes = useStore($watchWrites)
  const [note, setNote] = useState<null | WatchNote>(null)
  const writeKey = JSON.stringify([profileScopeKey(scope), account.connection_id])
  // By id only: another account can carry the same name.
  const watched = status.accounts.find(row => row.connection_id === account.connection_id)
  const asked = writes[writeKey]

  const setOn = useCallback(
    async (next: boolean) => {
      if ($watchWrites.get()[writeKey] !== undefined) {
        return
      }

      const queryKey = watchStatusQueryKey(scope)
      const target = next ? undefined : watched?.key

      setNote(null)
      setWrite(writeKey, next)

      try {
        const saved = await setAccountWatch(
          // The write goes to the machine the click happened on, even if the window moves meanwhile.
          connectorOwner(scope),
          target ?? `${account.connector}@${account.connection_id}`,
          next
        )

        // A read already underway can predate the write.
        await queryClient.cancelQueries({ queryKey })
        queryClient.setQueryData<AwarenessStatusResult>(queryKey, current => withSaved(current, account, saved))

        if (saved.warning) {
          // The backend's sentence names a terminal command.
          setNote({ kind: 'warning', text: copy.signInAgain })
        }
      } catch (cause) {
        const error = asConnectorError(cause)
        // A refusal is the backend's own sentence; anything else (a dropped connection) is put in plain words.
        const refused = error.reason !== undefined && error.message.trim() !== ''

        setNote({ kind: 'error', text: refused ? error.message : readableError(error, copy.failed).message })
      } finally {
        setWrite(writeKey, undefined)
        void queryClient.invalidateQueries({ queryKey })
      }
    },
    [account, copy, scope, watched?.key, writeKey]
  )

  return { note, on: asked ?? watched !== undefined, pending: asked !== undefined, setOn, watched }
}
