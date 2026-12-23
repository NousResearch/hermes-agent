import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { peekConfigReadOrigin } from '@/hermes'
import { type ConnectionScopeDescriptor, connectionScopeSuffix } from '@/lib/connection-scoped'
import { readKey, writeKey } from '@/lib/storage'
import { normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'

const KEY_PREFIX = 'hermes-desktop-resume-last-session-v1:'

function storageKey(profile: string, connection?: ConnectionScopeDescriptor | null): string {
  return `${KEY_PREFIX}${normalizeProfileKey(profile)}${connectionScopeSuffix(connection, false)}`
}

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

/** What this agent's record last said, for a launch that has yet to reach it; `undefined` when it never has. */
export function savedResumeLastSession(
  profile: string,
  connection?: ConnectionScopeDescriptor | null
): boolean | undefined {
  const saved = readKey(storageKey(profile, connection))

  return saved === null ? undefined : saved === '1'
}

/**
 * `display.resume_last_session` gates the launch's return to the last chat. `undefined` while the
 * record is still loading holds the restore latch open; a failed fetch falls back to the default
 * (resume).
 */
export function useResumeLastSession(profile: string): boolean | undefined {
  const connection = useStore($connection)
  // Track dataUpdatedAt and isFetching so a refetch that keeps the same object reference via
  // structuralSharing (after re-stamping the read-origin WeakMap) still re-renders and invalidates
  // React Compiler memoization, even when two responses land in the same millisecond.
  const { data, dataUpdatedAt, isError, isFetching, isPending } = useHermesConfigRecord()
  const targetProfile = normalizeProfileKey(profile)
  const origin = dataUpdatedAt >= 0 || !isFetching ? peekConfigReadOrigin(data) : undefined
  const matchesTarget = Boolean(
    data &&
      connection &&
      origin?.profile &&
      normalizeProfileKey(origin.profile) === targetProfile &&
      originMatchesConnection(origin.connectionId, connection)
  )
  const resume = (data?.display as { resume_last_session?: unknown } | undefined)?.resume_last_session !== false

  useEffect(() => {
    if (matchesTarget && connection) {
      writeKey(storageKey(targetProfile, connection), resume ? '1' : '0')
    }
  }, [connection, matchesTarget, resume, targetProfile])

  if (isPending || (data && !matchesTarget && !isError)) {
    return undefined
  }

  return isError && !matchesTarget ? true : resume
}
