import type { QueryClient } from '@tanstack/react-query'
import {
  MutationObserver,
  onlineManager,
  type Query,
  type QueryCacheNotifyEvent,
  type QueryKey,
  QueryObserver,
  type QueryObserverResult,
  queryOptions,
  useQuery,
  useQueryClient,
  type UseQueryOptions,
  type UseQueryResult
} from '@tanstack/react-query'
import type { ReadableAtom } from 'nanostores'
import { useEffect, useMemo } from 'react'

import { $apiRequestScope, getApiRequestConnection, getApiRequestProfile } from '@/api/client'
import type { LocalModelsScope } from '@/api/local-models'
import {
  getLocalCatalog,
  getLocalHardware,
  getLocalModelsJobs,
  getLocalModelsStatus,
  installLocalRuntime
} from '@/hermes'
import { translateNow } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { useStoresSelector } from '@/lib/use-session-slice'
import { notify, notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import type { LocalCatalogModel, LocalHardware, LocalModelsStatus, LocalRuntimeJob } from '@/types/hermes'

export interface LocalModelsOwner extends LocalModelsScope {
  // Legacy primary routes have no registry pin. Fence them by endpoint instead.
  legacyBaseUrl?: string
}

export function localModelsOwner(profile?: string, connectionId?: string | null): LocalModelsOwner {
  const pin: string | null = connectionId ?? getApiRequestConnection()

  return {
    connectionId: pin,
    profile: profile ?? getApiRequestProfile() ?? 'default',
    ...(pin ? {} : { legacyBaseUrl: $connection.get()?.baseUrl ?? '' })
  }
}

export function useLocalModelsOwner(profile?: string, connectionId?: string | null): LocalModelsOwner {
  const identity: string = useStoresSelector([$apiRequestScope, $connection], (): string =>
    JSON.stringify(localModelsOwner(profile, connectionId))
  )

  return useMemo((): LocalModelsOwner => JSON.parse(identity) as LocalModelsOwner, [identity])
}

export function localModelsKey(owner: LocalModelsOwner, resource?: string): QueryKey {
  return [
    'local-models',
    owner.connectionId ?? `legacy:${owner.legacyBaseUrl ?? ''}`,
    owner.profile,
    ...(resource ? [resource] : [])
  ]
}

// A legacy (unpinned) owner is fenced by the endpoint it was minted for;
// once the primary connection moves, its requests and toasts must stop.
export function isLocalModelsOwnerLive(owner: LocalModelsOwner): boolean {
  return Boolean(owner.connectionId) || owner.legacyBaseUrl === ($connection.get()?.baseUrl ?? '')
}

export function localModelsRequestScope(owner: LocalModelsOwner): LocalModelsScope {
  assertLocalModelsOwnerLive(owner)

  return { connectionId: owner.connectionId, profile: owner.profile }
}

export function assertLocalModelsOwnerLive(owner: LocalModelsOwner): void {
  if (!isLocalModelsOwnerLive(owner)) {
    throw new Error(translateNow('settings.localModels.connectionChanged'))
  }
}

export function isCurrentLocalModelsOwner(owner: LocalModelsOwner): boolean {
  return JSON.stringify(localModelsKey(owner)) === JSON.stringify(localModelsKey(localModelsOwner()))
}

export function localModelsNotificationTitle(owner: LocalModelsOwner): string {
  assertLocalModelsOwnerLive(owner)
  const title: string = translateNow('settings.localModels.title')

  return isCurrentLocalModelsOwner(owner)
    ? title
    : `${title} · ${owner.connectionId ?? owner.legacyBaseUrl} / ${owner.profile}`
}

export function localModelsStatusOptions(owner: LocalModelsOwner): UseQueryOptions<LocalModelsStatus> {
  return queryOptions({
    queryKey: localModelsKey(owner, 'status'),
    queryFn: async (): Promise<LocalModelsStatus> => {
      const status: LocalModelsStatus = await getLocalModelsStatus(localModelsRequestScope(owner))
      assertLocalModelsOwnerLive(owner)

      return status
    },
    retry: false
  })
}

const STATUS_POLL_MS = 2_000

interface StatusWatch {
  observer: QueryObserver<LocalModelsStatus>
  liveUsers: number
  users: number
}
const statusWatches: WeakMap<QueryClient, Map<string, StatusWatch>> = new WeakMap()

// One cached read per owner. It polls only while a `live` consumer (the
// Local Models page, an open picker) is mounted or the server itself reports
// a model loading; job completions and owner changes re-read through
// refreshLocalModels, so idle sessions stay quiet.
export function useLocalModelsStatus(
  owner: LocalModelsOwner,
  enabled: boolean = true,
  live: boolean = false
): UseQueryResult<LocalModelsStatus> {
  const client: QueryClient = useQueryClient()
  const result: UseQueryResult<LocalModelsStatus> = useQuery({ ...localModelsStatusOptions(owner), enabled: false })
  useEffect((): (() => void) | undefined => {
    if (!enabled) {
      return
    }

    let watches: Map<string, StatusWatch> | undefined = statusWatches.get(client)

    if (!watches) {
      watches = new Map()
      statusWatches.set(client, watches)
    }

    const key: string = JSON.stringify(localModelsKey(owner, 'status'))
    let watch: StatusWatch | undefined = watches.get(key)

    if (!watch) {
      const created: StatusWatch = { liveUsers: 0, observer: undefined as never, users: 0 }

      created.observer = new QueryObserver<LocalModelsStatus>(client, {
        ...localModelsStatusOptions(owner),
        refetchInterval: (query): number | false =>
          created.liveUsers > 0 || Object.keys(query.state.data?.loading ?? {}).length > 0 ? STATUS_POLL_MS : false
      })
      watch = created
      watches.set(key, watch)
      created.observer.subscribe((): void => {})
    }

    const acquired: StatusWatch = watch
    acquired.users += 1

    if (live) {
      acquired.liveUsers += 1
      acquired.observer.setOptions(acquired.observer.options)

      if (Date.now() - acquired.observer.getCurrentQuery().state.dataUpdatedAt >= STATUS_POLL_MS) {
        void acquired.observer.refetch()
      }
    }

    return (): void => {
      acquired.users -= 1

      if (live) {
        acquired.liveUsers -= 1
      }

      if (acquired.users === 0) {
        acquired.observer.destroy()
        watches.delete(key)
      }
    }
  }, [client, owner, enabled, live])

  return result
}

export function localModelsCatalogOptions(owner: LocalModelsOwner): UseQueryOptions<LocalCatalogModel[]> {
  return queryOptions({
    queryKey: localModelsKey(owner, 'catalog'),
    queryFn: async (): Promise<LocalCatalogModel[]> => {
      const { models } = await getLocalCatalog(localModelsRequestScope(owner))
      assertLocalModelsOwnerLive(owner)

      return models
    },
    retry: false
  })
}

export function localModelsHardwareOptions(owner: LocalModelsOwner): UseQueryOptions<LocalHardware> {
  return queryOptions({
    queryKey: localModelsKey(owner, 'hardware'),
    queryFn: async (): Promise<LocalHardware> => {
      const hardware: LocalHardware = await getLocalHardware(localModelsRequestScope(owner))
      assertLocalModelsOwnerLive(owner)

      return hardware
    },
    retry: false
  })
}

const EMPTY_JOBS: readonly LocalRuntimeJob[] = []

function isActive(status: LocalRuntimeJob['status']): boolean {
  return status === 'paused' || status === 'running'
}

export function localModelsJobsOptions(owner: LocalModelsOwner): UseQueryOptions<readonly LocalRuntimeJob[]> {
  return queryOptions({
    queryKey: localModelsKey(owner, 'jobs'),
    refetchOnMount: 'always',
    queryFn: async (): Promise<readonly LocalRuntimeJob[]> => {
      const { jobs } = await getLocalModelsJobs(localModelsRequestScope(owner))
      assertLocalModelsOwnerLive(owner)

      // Normalize backend ordering; QueryClient does all structural sharing.
      return [...jobs].sort((a: LocalRuntimeJob, b: LocalRuntimeJob): number => a.job_id.localeCompare(b.job_id))
    },
    refetchInterval: (query: Query<readonly LocalRuntimeJob[]>): number | false => {
      if (!isLocalModelsOwnerLive(owner)) {
        return false
      }

      const jobs: readonly LocalRuntimeJob[] = query.state.data ?? EMPTY_JOBS

      return jobs.some((job: LocalRuntimeJob): boolean => job.status === 'running')
        ? 700
        : jobs.some((job: LocalRuntimeJob): boolean => job.status === 'paused')
          ? 3_000
          : false
    },
    refetchIntervalInBackground: true,
    retry: false
  })
}

// Only observers and transition identities live here. All payloads, request
// deduplication, structural sharing and poll scheduling belong to QueryClient.
interface JobsWatch {
  observer: QueryObserver<readonly LocalRuntimeJob[]>
  trailing: boolean
}
const watchers: WeakMap<QueryClient, Map<string, JobsWatch>> = new WeakMap()

// Route publication and mounted surfaces can all discover the same owner.
// Share in-flight and just-finished reads, but never suppress a mutation or
// reconnect signal on the strength of a cached idle result.
const DISCOVERY_FRESH_MS = 1_000

function discoverLocalRuntimeJobs(owner: LocalModelsOwner, client: QueryClient): void {
  const key = localModelsKey(owner, 'jobs')
  const state = client.getQueryState(key)

  if (
    !onlineManager.isOnline() ||
    watchers.get(client)?.has(JSON.stringify(key)) ||
    (state?.status === 'success' && Date.now() - state.dataUpdatedAt < DISCOVERY_FRESH_MS)
  ) {
    return
  }

  watchLocalRuntimeJobs(owner, client)
}

export function followLocalRuntimeJobRoute(
  ready: () => boolean,
  client: QueryClient = queryClient,
  profileSwap?: ReadableAtom<string | null>
): () => void {
  let pending = false
  let queued = false
  let stopped = false
  const flush = () => {
    if (queued || !pending) {
      return
    }

    queued = true
    queueMicrotask(() => {
      queued = false
      // A profile swap can publish the primary's `default` scope before the
      // selected profile and its descriptor land in a later microtask.
      if (stopped || profileSwap?.get() != null) {
        return
      }

      pending = false
      if (ready()) {
        discoverLocalRuntimeJobs(localModelsOwner(), client)
      }
    })
  }
  const offScope = $apiRequestScope.listen(() => {
    pending = true
    flush()
  })
  const offSwap = profileSwap?.listen(target => {
    if (target === null) {
      flush()
    }
  })

  return () => {
    stopped = true
    offScope()
    offSwap?.()
  }
}

export function refreshLocalModels(owner: LocalModelsOwner, client: QueryClient = queryClient): void {
  if (!owner.connectionId && !isCurrentLocalModelsOwner(owner)) {
    return
  }

  void client.invalidateQueries(
    { queryKey: localModelsKey(owner), predicate: (query: Query): boolean => query.queryKey[3] !== 'jobs' },
    { cancelRefetch: false }
  )
  void client.invalidateQueries(
    {
      predicate: (query: Query): boolean =>
        query.queryKey[0] === 'model-options' &&
        query.queryKey[1] === owner.profile &&
        (owner.connectionId ? query.queryKey[4] === owner.connectionId : query.queryKey.length === 3)
    },
    { cancelRefetch: false }
  )
}

export function watchLocalRuntimeJobs(
  owner: LocalModelsOwner = localModelsOwner(),
  client: QueryClient = queryClient
): void {
  if (!isLocalModelsOwnerLive(owner)) {
    return
  }

  let owners = watchers.get(client)

  if (!owners) {
    owners = new Map()
    watchers.set(client, owners)
    client.getQueryCache().subscribe((event: QueryCacheNotifyEvent): void => {
      if (event.type === 'removed') {
        const id: string = JSON.stringify(event.query.queryKey)
        watchers.get(client)?.get(id)?.observer.destroy()
        watchers.get(client)?.delete(id)
      }
    })
  }

  const key: QueryKey = localModelsKey(owner, 'jobs')
  const id: string = JSON.stringify(key)

  const existing = owners.get(id)

  if (existing) {
    // A start/control/reconnect signal may postdate the in-flight snapshot.
    // Keep one trailing read, even if that first snapshot is empty.
    if (client.getQueryState(key)?.fetchStatus !== 'idle') {
      existing.trailing = true
    } else {
      void existing.observer.refetch({ cancelRefetch: false })
    }

    return
  }

  const observer: QueryObserver<readonly LocalRuntimeJob[]> = new QueryObserver<readonly LocalRuntimeJob[]>(
    client,
    localModelsJobsOptions(owner)
  )

  const watch: JobsWatch = { observer, trailing: false }
  const owned = owners
  owned.set(id, watch)
  const cached = observer.getCurrentResult().data ?? EMPTY_JOBS
  let active = new Set(cached.filter(job => isActive(job.status)).map(job => job.job_id))
  let downloading = new Set(runningModelDownloads(cached).map(job => job.job_id))
  const settledNotified: Set<string> = new Set()
  const releaseOrRefetch = (): void => {
    if (!isLocalModelsOwnerLive(owner) || (!watch.trailing && active.size === 0)) {
      owned.delete(id)
      observer.destroy()
    } else if (watch.trailing) {
      watch.trailing = false
      queueMicrotask(() => {
        if (owned.get(id) === watch) {
          void observer.refetch({ cancelRefetch: false })
        }
      })
    }
  }

  observer.subscribe((result: QueryObserverResult<readonly LocalRuntimeJob[]>): void => {
    if (result.fetchStatus !== 'idle') {
      return
    }

    if (!result.isSuccess) {
      // A failed read can't tell us that previously running work settled.
      releaseOrRefetch()
      return
    }

    const jobs: readonly LocalRuntimeJob[] = result.data

    const nextDownloads: Set<string> = new Set(
      runningModelDownloads(jobs).map((job: LocalRuntimeJob): string => job.job_id)
    )

    let changed: boolean = [...downloading].some((jobId: string): boolean => !nextDownloads.has(jobId))
    // A stale legacy owner still settles its bookkeeping; it just has no
    // toast to show — a throw here would abort the whole listener instead.
    const live: boolean = isLocalModelsOwnerLive(owner)

    for (const job of jobs) {
      if (isActive(job.status) || !active.has(job.job_id) || settledNotified.has(job.job_id)) {
        continue
      }

      settledNotified.add(job.job_id)
      changed = true

      if (live) {
        notifySettled(owner, job)
      }
    }

    active = new Set(
      jobs
        .filter((job: LocalRuntimeJob): boolean => isActive(job.status))
        .map((job: LocalRuntimeJob): string => job.job_id)
    )
    downloading = nextDownloads

    if (changed) {
      refreshLocalModels(owner, client)
    }

    releaseOrRefetch()
  })
}

export function useLocalRuntimeJobs<T>(
  owner: LocalModelsOwner,
  select: (jobs: readonly LocalRuntimeJob[]) => T,
  enabled: boolean = true
): T {
  const client: QueryClient = useQueryClient()
  const result: UseQueryResult<T> = useQuery({ ...localModelsJobsOptions(owner), enabled: false, select })
  useEffect((): void => {
    if (enabled) {
      discoverLocalRuntimeJobs(owner, client)
    }
  }, [client, owner, enabled])

  return result.data ?? select(EMPTY_JOBS)
}

function notifySettled(owner: LocalModelsOwner, job: LocalRuntimeJob): void {
  if (job.status === 'done') {
    notify({
      durationMs: 6_000,
      kind: 'success',
      title: localModelsNotificationTitle(owner),
      message:
        job.kind === 'model-download'
          ? translateNow('settings.localModels.downloadDoneToast', job.target)
          : job.kind === 'model-activate'
            ? translateNow('settings.localModels.activateDoneToast', job.target)
            : job.kind === 'quickstart'
              ? translateNow('settings.localModels.quickstartDoneToast', job.target)
              : translateNow('settings.localModels.installDoneToast')
    })
  } else {
    notifyError(
      new Error(job.error ?? job.detail ?? 'failed'),
      localModelsNotificationTitle(owner) +
        ': ' +
        (job.kind === 'model-download'
          ? translateNow('settings.localModels.downloadFailed', job.target)
          : job.kind === 'model-activate'
            ? translateNow('settings.localModels.activateFailed', job.target)
            : job.kind === 'quickstart'
              ? translateNow('settings.localModels.quickstartFailed')
              : translateNow('settings.localModels.installFailed'))
    )
  }
}

// Selector: the in-flight (running or paused) download job for a catalog
// model id, if any. Paused stays visible — the row parks, it doesn't
// vanish (progress loss is information loss).
export function runningDownloadFor(jobs: readonly LocalRuntimeJob[], modelId: string): LocalRuntimeJob | null {
  return jobs.find(j => j.kind === 'model-download' && isActive(j.status) && j.model_id === modelId) ?? null
}

// Selector: every model on its way to the library right now — plain
// downloads plus quickstart runs while they are still fetching bytes
// (later quickstart phases mean the model is staged and activating),
// paused ones included. The model picker renders these as disabled
// progress rows.
const DOWNLOAD_PHASES = new Set([
  'starting',
  'installing-runtime',
  'downloading-runtime',
  'unpacking-runtime',
  'verifying-runtime',
  'downloading'
])

export function runningModelDownloads(jobs: readonly LocalRuntimeJob[]): LocalRuntimeJob[] {
  return jobs.filter(
    j =>
      isActive(j.status) && (j.kind === 'model-download' || (j.kind === 'quickstart' && DOWNLOAD_PHASES.has(j.phase)))
  )
}

export function runningRuntimeInstall(jobs: readonly LocalRuntimeJob[]): LocalRuntimeJob | null {
  return jobs.find(j => j.kind === 'runtime-install' && isActive(j.status)) ?? null
}

interface RuntimeInstallResult {
  backend: string
  job_id: string
  tag: string
}

export function localRuntimeInstallStarting(
  owner: LocalModelsOwner = localModelsOwner(),
  client: QueryClient = queryClient
): boolean {
  return client.isMutating({ mutationKey: localModelsKey(owner, 'install') }) > 0
}

export function localRuntimeInstallBusy(
  owner: LocalModelsOwner = localModelsOwner(),
  client: QueryClient = queryClient
): boolean {
  const jobs: readonly LocalRuntimeJob[] = client.getQueryData(localModelsKey(owner, 'jobs')) ?? EMPTY_JOBS

  return (
    localRuntimeInstallStarting(owner, client) ||
    jobs.some(
      (job: LocalRuntimeJob): boolean =>
        isActive(job.status) && (job.kind === 'runtime-install' || job.kind === 'quickstart')
    )
  )
}

export async function startLocalRuntimeInstall(
  owner: LocalModelsOwner = localModelsOwner(),
  client: QueryClient = queryClient
): Promise<void> {
  if (localRuntimeInstallBusy(owner, client)) {
    return
  }

  const observer: MutationObserver<RuntimeInstallResult, Error, void> = new MutationObserver(client, {
    mutationKey: localModelsKey(owner, 'install'),
    mutationFn: (): Promise<RuntimeInstallResult> => installLocalRuntime(undefined, localModelsRequestScope(owner))
  })

  try {
    await observer.mutate()
    watchLocalRuntimeJobs(owner, client)
    await client.fetchQuery({ ...localModelsJobsOptions(owner), staleTime: 0 })
  } catch (error) {
    if (isCurrentLocalModelsOwner(owner)) {
      notifyError(error, translateNow('settings.localModels.installFailed'))
    }
  }
}

const updateNotified: Set<string> = new Set()

export async function checkLocalRuntimeUpdate(owner: LocalModelsOwner = localModelsOwner()): Promise<void> {
  const identity: string = JSON.stringify(localModelsKey(owner))

  if (updateNotified.has(identity)) {
    return
  }

  try {
    const status: LocalModelsStatus = await queryClient.fetchQuery(localModelsStatusOptions(owner))
    assertLocalModelsOwnerLive(owner)

    if (status.enabled && status.update_available && !updateNotified.has(identity)) {
      updateNotified.add(identity)
      notify({
        durationMs: 10_000,
        kind: 'info',
        title: localModelsNotificationTitle(owner),
        message: translateNow('settings.localModels.updateToast', status.configured_tag)
      })
    }
  } catch {
    // Older backends may not have this endpoint. The next boot can retry.
  }
}
