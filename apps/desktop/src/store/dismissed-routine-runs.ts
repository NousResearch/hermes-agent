import { Codecs, persistentAtom } from '@/lib/persisted'

/** The failed run a person dismissed: its execution id, and the job's `last_run_at` for a backend
 *  that lists no execution (an older one, or a run whose ledger row was pruned). */
export interface DismissedRoutineRun {
  at: string
  id: string
}

const isDismissedRun = (value: unknown): value is DismissedRoutineRun =>
  Boolean(value) &&
  typeof (value as DismissedRoutineRun).at === 'string' &&
  typeof (value as DismissedRoutineRun).id === 'string'

/** One entry per routine, its latest dismissed run, keyed by `dismissedRunKey` (machine + agent + job).
 *  A machine-level preference (ui-preferences/keys.ts), so every window of this machine agrees. */
export const $dismissedRoutineRuns = persistentAtom<Record<string, DismissedRoutineRun>>(
  'hermes.desktop.routines.dismissedRuns.v1',
  {},
  Codecs.json(value =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).filter(([, run]) => isDismissedRun(run)))
      : {}
  )
)

/** `agentKey` is the agent's `agentSidebarKey`. */
export const dismissedRunKey = (agentKey: string, jobId: string) => `${agentKey}\u0000${jobId}`

/** Carry an agent's dismissals to its new key on a rename; drop them when it is deleted (`to` absent). */
export function rekeyDismissedRoutineRuns(from: string, to?: string): void {
  const prefix = dismissedRunKey(from, '')
  const entries = Object.entries($dismissedRoutineRuns.get())

  if (!entries.some(([key]) => key.startsWith(prefix))) {
    return
  }

  $dismissedRoutineRuns.set(
    Object.fromEntries(
      entries.flatMap(([key, run]) =>
        !key.startsWith(prefix)
          ? [[key, run]]
          : to === undefined
            ? []
            : [[dismissedRunKey(to, key.slice(prefix.length)), run]]
      )
    )
  )
}
