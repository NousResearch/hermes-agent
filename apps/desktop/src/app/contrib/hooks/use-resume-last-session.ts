import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { type ConnectionScopeDescriptor, connectionScopeSuffix } from '@/lib/connection-scoped'
import { readKey, writeKey } from '@/lib/storage'
import { $connection } from '@/store/session'

const KEY_PREFIX = 'hermes-desktop-resume-last-session-v1:'

function storageKey(profile: string, connection?: ConnectionScopeDescriptor | null): string {
  return `${KEY_PREFIX}${profile}${connectionScopeSuffix(connection, false)}`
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
  const { data, isPending } = useHermesConfigRecord()
  const resume = (data?.display as { resume_last_session?: unknown } | undefined)?.resume_last_session !== false
  const answered = Boolean(data)

  useEffect(() => {
    if (answered && connection) {
      writeKey(storageKey(profile, connection), resume ? '1' : '0')
    }
  }, [answered, connection, profile, resume])

  return isPending ? undefined : resume
}
