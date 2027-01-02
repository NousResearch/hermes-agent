import type { DesktopUpdateStatus } from '@/global'
import type { BackendUpdateCheckResponse } from '@/types/hermes'

export function mapBackendCheck(res: BackendUpdateCheckResponse): DesktopUpdateStatus {
  // The producer's contract (web_routers/actions.py): behind is 0 = up to
  // date, -1 = update available but the count is unknown (shallow clone
  // without a merge-base, unusable GitHub compare), null = the check could
  // not run at all. DesktopUpdateStatus types "unknown count" as null —
  // "never render it as a literal number" — so pass that through instead of
  // clamping the sentinel to a byte-identical copy of "up to date".
  const behind = res.behind === undefined ? 0 : res.behind

  // `behind: null` from a supported (git) backend is the endpoint's "the check
  // could not run" answer (GitHub unreachable, rate limited, offline) and
  // carries the explanation in `message`. Folding it to 0 made the overlay
  // report "the backend is on the latest version" whenever the check failed,
  // and hid that message. Surface the failure state the local check path
  // already uses so the overlay shows the reason and a retry; only a check
  // that actually ran may claim there is nothing to update. Backends that
  // cannot self-update also answer `behind: null`, but `can_apply: false`
  // renders the unsupported copy first — those must not become failures.
  const checkFailed = res.can_apply && res.behind === null

  const sourceVersion = res.rollback_to || res.source_version || undefined

  return {
    supported: res.can_apply,
    error: checkFailed ? 'check-failed' : undefined,
    message: res.message ?? undefined,
    updateAvailable: res.update_available,
    rollback: Boolean(res.rollback_to),
    held: res.held ?? undefined,
    sourceVersion,
    aheadOfRelease: typeof res.ahead_of_release === 'boolean' ? res.ahead_of_release : undefined,
    behind: behind === null || behind < 0 ? null : behind,
    currentVersion: res.current_version,
    channel: res.channel?.trim() || undefined,
    channelSelectable: res.channel_selectable === true ? true : undefined,
    branch: res.branch?.trim() || undefined,
    source: res.source?.trim() || undefined,
    repository: res.repository?.trim() || undefined,
    latestTag: res.update_available && res.source_version && !res.rollback_to ? `v${res.source_version}` : undefined,
    targetSha: res.update_available ? `backend:${res.current_version}` : undefined,
    commits: res.commits,
    fetchedAt: Date.now()
  }
}

export interface RunCheckOptions {
  key: string
  stillOnKey: () => boolean
  execute: () => Promise<DesktopUpdateStatus>
  commit: (status: DesktopUpdateStatus) => void
  onError: (error: unknown) => DesktopUpdateStatus
  commitError: (fallback: DesktopUpdateStatus) => void
  readCached: () => DesktopUpdateStatus | null
  onSettle: () => void
  retry: () => Promise<DesktopUpdateStatus | null>
}

export interface UpdateCheckLane {
  isCacheCurrent: () => boolean
  saveGeneration: () => number
  inFlight: (key: string) => Promise<DesktopUpdateStatus | null> | null
  runCheck: (options: RunCheckOptions) => Promise<DesktopUpdateStatus | null>
  runSave: (
    key: string,
    execute: (isCurrent: () => boolean) => Promise<DesktopUpdateStatus>,
    readCached: () => DesktopUpdateStatus | null,
    onSettle: () => void
  ) => Promise<DesktopUpdateStatus>
}

/**
 * Coordinates overlapping update checks and channel saves on one target (client or backend).
 * A channel save supersedes any in-flight check; callers awaiting a superseded check wait
 * for the active save on the same key and, if that save rejects (e.g. persisted then probe
 * failed), re-check instead of returning the pre-save cached status.
 */
export function createUpdateCheckLane(): UpdateCheckLane {
  let generation = 0
  let lastSaveGen = 0
  let lastSettledStatusGen = 0
  let lastFailedSaveGen = 0
  let activeSave: { key: string; promise: Promise<DesktopUpdateStatus | null> } | null = null
  let activeCheck: { key: string; gen: number; promise: Promise<DesktopUpdateStatus | null> } | null = null

  const resolveSuperseded = async (
    key: string,
    gen: number,
    stillOnKey: () => boolean,
    readCached: () => DesktopUpdateStatus | null,
    retry: () => Promise<DesktopUpdateStatus | null>
  ): Promise<DesktopUpdateStatus | null> => {
    if (!stillOnKey()) {
      return readCached()
    }
    if (activeSave?.key === key) {
      const saved = await activeSave.promise

      if (saved !== null) {
        return saved
      }

      return stillOnKey() ? await retry() : readCached()
    }
    if (lastFailedSaveGen > gen) {
      return stillOnKey() ? await retry() : readCached()
    }

    return readCached()
  }

  return {
    isCacheCurrent: (): boolean => lastSaveGen <= lastSettledStatusGen,
    saveGeneration: (): number => lastSaveGen,
    inFlight: (key: string): Promise<DesktopUpdateStatus | null> | null =>
      activeSave?.key === key ? activeSave.promise : activeCheck?.key === key ? activeCheck.promise : null,
    runCheck: (opts: RunCheckOptions): Promise<DesktopUpdateStatus | null> => {
      const gen = ++generation
      let checkPromise!: Promise<DesktopUpdateStatus | null>

      checkPromise = (async (): Promise<DesktopUpdateStatus | null> => {
        try {
          const status = await opts.execute()

          if (opts.stillOnKey() && gen === generation) {
            if (gen > lastFailedSaveGen) {
              lastFailedSaveGen = 0
            }
            if (!status.error && gen > lastSettledStatusGen) {
              lastSettledStatusGen = gen
            }
            opts.commit(status)

            return status
          }

          return await resolveSuperseded(opts.key, gen, opts.stillOnKey, opts.readCached, opts.retry)
        } catch (error) {
          const fallback = opts.onError(error)

          if (opts.stillOnKey() && gen === generation) {
            opts.commitError(fallback)

            return fallback
          }

          return await resolveSuperseded(opts.key, gen, opts.stillOnKey, opts.readCached, opts.retry)
        } finally {
          if (activeCheck?.gen === gen && activeCheck.promise === checkPromise) {
            activeCheck = null
          }
          if (gen === generation) {
            opts.onSettle()
          }
        }
      })()

      activeCheck = { key: opts.key, gen, promise: checkPromise }

      return checkPromise
    },
    runSave: (key, execute, readCached, onSettle): Promise<DesktopUpdateStatus> => {
      const gen = ++generation
      lastSaveGen = gen
      let settled!: Promise<DesktopUpdateStatus | null>

      const run = (async (): Promise<DesktopUpdateStatus> => {
        try {
          const status = await execute(() => gen === generation)

          if (gen === generation) {
            if (gen > lastFailedSaveGen) {
              lastFailedSaveGen = 0
            }
            if (!status.error && gen > lastSettledStatusGen) {
              lastSettledStatusGen = gen
            }

            return status
          }

          const newer = activeSave?.key === key && activeSave.promise !== settled ? await activeSave.promise : null

          return newer ?? readCached() ?? status
        } catch (error) {
          if (gen > lastFailedSaveGen) {
            lastFailedSaveGen = gen
          }
          throw error
        } finally {
          if (gen === generation) {
            if (activeSave?.promise === settled) {
              activeSave = null
            }
            onSettle()
          }
        }
      })()

      // Never return pre-save cache on rejection: null tells waiting checks to re-probe.
      settled = run.catch(() => null)
      activeSave = { key, promise: settled }

      return run
    }
  }
}
