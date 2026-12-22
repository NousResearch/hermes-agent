import { useEffect } from 'react'

import { useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { readKey, writeKey } from '@/lib/storage'

const KEY_PREFIX = 'hermes-desktop-resume-last-session-v1:'

/** What this agent's record last said, for a launch that has yet to reach it; `undefined` when it never has. */
export function savedResumeLastSession(profile: string): boolean | undefined {
  const saved = readKey(KEY_PREFIX + profile)

  return saved === null ? undefined : saved === '1'
}

/**
 * `display.resume_last_session` gates the launch's return to the last chat. `undefined` while the
 * record is still loading holds the restore latch open; a failed fetch falls back to the default
 * (resume).
 */
export function useResumeLastSession(profile: string): boolean | undefined {
  const { data, isPending } = useHermesConfigRecord()
  const resume = (data?.display as { resume_last_session?: unknown } | undefined)?.resume_last_session !== false
  const answered = Boolean(data)

  useEffect(() => {
    if (answered) {
      writeKey(KEY_PREFIX + profile, resume ? '1' : '0')
    }
  }, [answered, profile, resume])

  return isPending ? undefined : resume
}
