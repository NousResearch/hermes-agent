import { useIsMutating, useQuery } from '@tanstack/react-query'
import { type ReactElement, type ReactNode, useEffect, useId, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { NEW_CHAT_ROUTE } from '@/app/routes'
import { Button } from '@/components/ui/button'
import { ErrorBanner } from '@/components/ui/error-state'
import { useI18n } from '@/i18n'
import { Download, Monitor } from '@/lib/icons'
import {
  localModelsCatalogOptions,
  localModelsHardwareOptions,
  localModelsKey,
  type LocalModelsOwner,
  useLocalModelsOwner,
  useLocalModelsStatus,
  useLocalRuntimeJobs
} from '@/store/local-runtime-jobs'
import { usePortalShell } from '@/store/shell-variant'
import type { LocalCatalogModel, LocalModelsStatus, LocalRuntimeJob } from '@/types/hermes'

import { LocalModelDownloadActions, LocalModelDownloadProgress } from './local-model-download-progress'
import { isActiveStatus } from './local-models-actions'
import { LocalModelsBrowseSection } from './local-models-browse'
import { LocalModelsHardwareSection } from './local-models-hardware-section'
import { LocalModelsModelsSection } from './local-models-models-section'
import { LocalModelsOwnerProvider, useScopedLocalModelsOwner } from './local-models-owner'
import { LocalModelsQuickstart } from './local-models-quickstart'
import { LastKnownServerRow, LocalModelsRuntimeSection } from './local-models-runtime-section'
import { LocalModelsSectionFrame } from './local-models-section'
import { ListRow, SettingsContent, SettingsSkeleton } from './primitives'
import { ActiveProfileNote } from './profile-scope'
import { SettingsOverview } from './settings-card'

interface LocalModelsSettingsProps {
  /** The standalone Providers page's sub-view switcher (Portal only). */
  header?: ReactNode
}

interface SettingsRetryNoticeProps {
  fetching: boolean
  label: string
  message: string
  onRetry: () => void
}

// One inline failure surface for a query that failed without hiding the rest
// of the pane: translated message, retry button, never a raw error string.
function SettingsRetryNotice({ fetching, label, message, onRetry }: SettingsRetryNoticeProps): ReactElement {
  const notice = useId()

  return (
    <div className="grid gap-2" role="alert">
      <ErrorBanner>
        <span id={notice}>{message}</span>
      </ErrorBanner>
      <div className="flex flex-wrap items-center gap-2">
        <Button aria-describedby={notice} disabled={fetching} onClick={onRetry} size="sm" variant="secondary">
          {label}
        </Button>
      </div>
    </div>
  )
}

export function LocalModelsSettings({ header }: LocalModelsSettingsProps = {}): ReactElement {
  const owner: LocalModelsOwner = useLocalModelsOwner()

  return (
    <LocalModelsOwnerProvider key={JSON.stringify(localModelsKey(owner))} value={owner}>
      <ScopedLocalModelsSettings header={header} />
    </LocalModelsOwnerProvider>
  )
}

interface SetupState {
  configure: boolean
  installStarting: boolean
  runningQuickstart: LocalRuntimeJob | undefined
}

function localModelsLayout(
  status: LocalModelsStatus,
  catalog: LocalCatalogModel[] | undefined,
  jobs: readonly LocalRuntimeJob[],
  { configure, installStarting, runningQuickstart }: SetupState
) {
  const needsSetup = status.models.length === 0
  // Never automatically choose a spilled model. Existing jobs and failed
  // installs need the full pane even before the catalog has answered.
  const heroModel = catalog?.find(c => c.recommended && c.fits) ?? null
  const otherActiveJob = jobs.some(
    j => (j.kind === 'runtime-install' || j.kind === 'model-download') && isActiveStatus(j.status)
  )
  const failedInstall = jobs.some(j => j.kind === 'runtime-install' && j.status === 'error')
  const needsControls = otherActiveJob || installStarting || failedInstall
  const showQuickstart = !needsControls && Boolean(runningQuickstart || (needsSetup && !configure && heroModel))
  // Don't flash an install action on a fresh machine while waiting for recommendations.
  const showRuntime =
    Boolean(catalog) ||
    status.runtime_installed ||
    status.server_running ||
    status.update_available ||
    !needsSetup ||
    configure ||
    needsControls

  return { heroModel, showQuickstart, showRuntime }
}

// A job's progress and its allowed actions are independent of status and catalog reads.
function ActiveTransfers({ jobs }: { jobs: readonly LocalRuntimeJob[] }): ReactElement {
  const owner = useScopedLocalModelsOwner()

  return (
    <>
      {jobs
        .filter(job => job.kind !== 'model-activate' && isActiveStatus(job.status))
        .map(job => (
          <ListRow
            action={<LocalModelDownloadActions job={job} owner={owner} />}
            below={<LocalModelDownloadProgress job={job} />}
            key={job.job_id}
            title={job.target}
          />
        ))}
    </>
  )
}

function ScopedLocalModelsSettings({ header }: LocalModelsSettingsProps): ReactElement {
  const redesign = usePortalShell()
  const owner: LocalModelsOwner = useScopedLocalModelsOwner()
  const installStarting: boolean = useIsMutating({ mutationKey: localModelsKey(owner, 'install') }) > 0
  const { t } = useI18n()
  const statusQuery = useLocalModelsStatus(owner, true, true)
  const status = statusQuery.data
  const hardwareQuery = useQuery(localModelsHardwareOptions(owner))
  const catalogQuery = useQuery(localModelsCatalogOptions(owner))
  const catalog = catalogQuery.isError ? undefined : catalogQuery.data
  // Quickstart escape hatch: true once the user asks for the full pane
  // (model list, HF browser) instead of the one-button setup card.
  const [configure, setConfigure] = useState<boolean>(false)

  const jobs: readonly LocalRuntimeJob[] = useLocalRuntimeJobs(
    owner,
    (value: readonly LocalRuntimeJob[]): readonly LocalRuntimeJob[] => value
  )

  // Setup flows end at the action, not the settings pane: when quickstart
  // finishes while the user is still HERE watching it, land them on a new
  // chat with the model ready to try. Unmount cancels the intent — a user
  // who navigated away mid-download keeps their place (no focus theft).
  // (Lives above the loading return: hooks run unconditionally.)
  const navigate = useNavigate()
  const seenQuickstarts = useRef(new Set<string>())

  const runningQuickstart = jobs.find(j => j.kind === 'quickstart' && isActiveStatus(j.status))

  useEffect(() => {
    // Event detection, not value mirroring: the ref only remembers which
    // job ids THIS mount saw running, so a 'done' already in the list on
    // mount (stale history) never triggers a navigation.
    const seen = seenQuickstarts.current

    for (const j of jobs) {
      if (j.kind !== 'quickstart') {
        continue
      }

      if (j.status === 'running') {
        seen.add(j.job_id)
      } else if (j.status === 'done' && seen.has(j.job_id)) {
        seen.delete(j.job_id)
        navigate(NEW_CHAT_ROUTE)
      }
    }
  }, [jobs, navigate])

  const hardware = hardwareQuery.isError ? (
    <LocalModelsSectionFrame icon={Monitor} title={t.settings.localModels.hardwareTitle}>
      <SettingsRetryNotice
        fetching={hardwareQuery.isFetching}
        label={t.common.retry}
        message={`${t.settings.localModels.hardwareTitle}: ${t.settings.config.failedLoad}`}
        onRetry={() => void hardwareQuery.refetch()}
      />
    </LocalModelsSectionFrame>
  ) : (
    <LocalModelsHardwareSection hardware={hardwareQuery.data} />
  )

  // Keep the switcher reachable. A failed refresh may still have old data:
  // never turn that into a new setup action for this machine.
  if (!status || statusQuery.isError) {
    return (
      <SettingsContent>
        {header}
        <ActiveProfileNote className={redesign ? undefined : 'mb-5'} />
        {!hardwareQuery.isPending && hardware}
        {statusQuery.isError ? (
          <SettingsRetryNotice
            fetching={statusQuery.isFetching}
            label={t.common.retry}
            message={`${t.settings.localModels.runtimeTitle}: ${t.settings.config.failedLoad}`}
            onRetry={() => void statusQuery.refetch()}
          />
        ) : (
          <SettingsSkeleton inline sections={[{ rows: 2 }]} />
        )}
        {status && <LastKnownServerRow status={status} />}
        <ActiveTransfers jobs={jobs} />
      </SettingsContent>
    )
  }

  const lastError = jobs.find(j => j.status === 'error')

  const { heroModel, showQuickstart, showRuntime } = localModelsLayout(status, catalog, jobs, {
    configure,
    installStarting,
    runningQuickstart
  })

  if (showQuickstart) {
    return (
      <LocalModelsQuickstart
        header={header}
        heroModel={heroModel}
        job={runningQuickstart ?? null}
        lastError={lastError}
        onConfigure={() => setConfigure(true)}
      />
    )
  }

  const sections = (
    <>
      {showRuntime && <LocalModelsRuntimeSection jobs={jobs} lastError={lastError} status={status} />}
      {(showRuntime || !hardwareQuery.isPending) && hardware}
      {catalog ? (
        <>
          <LocalModelsModelsSection catalog={catalog} jobs={jobs} lastError={lastError} status={status} />
          <LocalModelsBrowseSection />
        </>
      ) : (
        <LocalModelsSectionFrame icon={Download} title={t.settings.localModels.modelsTitle}>
          <ActiveTransfers jobs={jobs.filter(job => job.kind === 'model-download')} />
          {catalogQuery.isError ? (
            <SettingsRetryNotice
              fetching={catalogQuery.isFetching}
              label={t.common.retry}
              message={t.modelPicker.loadFailed}
              onRetry={() => void catalogQuery.refetch()}
            />
          ) : (
            <p className="py-1 text-muted-foreground">{t.common.loading}</p>
          )}
        </LocalModelsSectionFrame>
      )}
    </>
  )

  return (
    <SettingsContent>
      {header}
      <ActiveProfileNote className={redesign ? undefined : 'mb-5'} />
      {redesign ? <SettingsOverview>{sections}</SettingsOverview> : sections}
    </SettingsContent>
  )
}
