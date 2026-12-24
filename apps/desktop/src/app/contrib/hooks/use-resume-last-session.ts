import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { $apiRequestScope } from '@/api/client'
import { useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { peekConfigReadOrigin } from '@/hermes'
import type { ConnectionScopeDescriptor } from '@/lib/connection-scoped'
import { normalizeProfileKey } from '@/store/profile'
import { savedResumeLastSession, writeResumeLastSession } from '@/store/resume-last-session'
import { $connection } from '@/store/session'

export { savedResumeLastSession }

function originMatchesConnection(
  originConnectionId: string | undefined,
  connection: ConnectionScopeDescriptor
): boolean {
  const actual = originConnectionId?.trim() || ''

  if (connection.mode === 'remote') {
    return actual === (connection.connectionId?.trim() || '')
  }

  return actual === '' || actual === LOCAL_CONNECTION_ID
}

/**
 * `display.resume_last_session` gates the launch's return to the last chat. `undefined` while the
 * record is still loading holds the restore latch open; a failed fetch falls back to the default
 * (resume).
 */
// Track which target scopes already triggered a refetch for a given mismatched config record object.
const refetchedMismatchScopes = new WeakMap<object, Set<string>>()

export function useResumeLastSession(profile: string): boolean | undefined {
  const connection = useStore($connection)
  const ambient = useStore($apiRequestScope)
  // Track dataUpdatedAt and isFetching so a refetch that keeps the same object reference via
  // structuralSharing (after re-stamping the read-origin WeakMap) still re-renders and invalidates
  // React Compiler memoization, even when two responses land in the same millisecond.
  const { data, dataUpdatedAt, isError, isFetching, isPending, refetch } = useHermesConfigRecord()
  const targetProfile = normalizeProfileKey(profile)
  const origin = dataUpdatedAt >= 0 || !isFetching ? peekConfigReadOrigin(data) : undefined
  const matchesTarget = Boolean(
    data &&
    connection &&
    origin?.profile &&
    normalizeProfileKey(origin.profile) === targetProfile &&
    originMatchesConnection(origin.connectionId, connection)
  )
  const ambientMatches = Boolean(
    connection &&
    normalizeProfileKey(ambient.profile ?? 'default') === targetProfile &&
    originMatchesConnection(ambient.connectionId ?? undefined, connection)
  )
  const resume = (data?.display as { resume_last_session?: unknown } | undefined)?.resume_last_session !== false

  useEffect(() => {
    if (matchesTarget && connection) {
      if (data) {
        refetchedMismatchScopes.delete(data)
      }
      writeResumeLastSession(targetProfile, resume, connection)

      return
    }

    if (data && connection && !isFetching && !isPending && !isError && ambientMatches) {
      const scopeKey = `${targetProfile}|${connection.connectionId ?? ''}`
      let seen = refetchedMismatchScopes.get(data)
      if (!seen) {
        seen = new Set()
        refetchedMismatchScopes.set(data, seen)
      }
      if (!seen.has(scopeKey)) {
        seen.add(scopeKey)
        void refetch()
      }
    }
  }, [ambientMatches, connection, data, isError, isFetching, isPending, matchesTarget, refetch, resume, targetProfile])

  if (isPending || (data && !matchesTarget && !isError)) {
    return undefined
  }

  return isError && !matchesTarget ? true : resume
}
