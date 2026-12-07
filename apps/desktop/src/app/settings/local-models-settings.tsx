import { useIsMutating, useQuery } from '@tanstack/react-query'
import { type ReactElement, type ReactNode, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { NEW_CHAT_ROUTE } from '@/app/routes'
import {
  localEnginesQueryOptions,
  localModelsCatalogOptions,
  localModelsHardwareOptions,
  localModelsKey,
  type LocalModelsOwner,
  useLocalModelsOwner,
  useLocalModelsStatus,
  useLocalRuntimeJobs
} from '@/store/local-runtime-jobs'
import { usePortalShell } from '@/store/shell-variant'
import type { LocalRuntimeJob } from '@/types/hermes'

import { isActiveStatus } from './local-models-actions'
import { LocalModelsBrowseSection } from './local-models-browse'
import { LLAMACPP_ENGINE, LocalModelsEnginesSection, visibleEngineModels } from './local-models-engines-section'
import { LocalModelsHardwareSection } from './local-models-hardware-section'
import { LocalModelsModelsSection } from './local-models-models-section'
import { LocalModelsOwnerProvider, useScopedLocalModelsOwner } from './local-models-owner'
import { LocalModelsQuickstart } from './local-models-quickstart'
import { LocalModelsRuntimeSection } from './local-models-runtime-section'
import { SettingsContent, SettingsSkeleton } from './primitives'
import { ActiveProfileNote } from './profile-scope'
import { SettingsOverview } from './settings-card'

interface LocalModelsSettingsProps {
  /** The standalone Providers page's sub-view switcher (Portal only). */
  header?: ReactNode
}

export function LocalModelsSettings({ header }: LocalModelsSettingsProps = {}): ReactElement {
  const owner: LocalModelsOwner = useLocalModelsOwner()

  return (
    <LocalModelsOwnerProvider key={JSON.stringify(localModelsKey(owner))} value={owner}>
      <ScopedLocalModelsSettings header={header} />
    </LocalModelsOwnerProvider>
  )
}

function ScopedLocalModelsSettings({ header }: LocalModelsSettingsProps): ReactElement {
  const redesign = usePortalShell()
  const owner: LocalModelsOwner = useScopedLocalModelsOwner()
  const installStarting: boolean = useIsMutating({ mutationKey: localModelsKey(owner, 'install') }) > 0
  const { data: status } = useLocalModelsStatus(owner, true, true)
  const { data: hardware } = useQuery(localModelsHardwareOptions(owner))
  const { data: catalog } = useQuery(localModelsCatalogOptions(owner))
  // A server without the engines routes (or a failing read) just means "no plugin engines": the pane
  // stays the llama.cpp pane. Only the quickstart hero decision waits for this read (below).
  const { data: engines, isPending: enginesPending } = useQuery(localEnginesQueryOptions(owner))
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

  if (!status || !catalog) {
    return <SettingsSkeleton sections={[{ rows: 2 }, { rows: 4 }]} />
  }

  const lastError = jobs.find(j => j.status === 'error')

  // Until something is servable (runtime + at least one model), the pane
  // leads with the quickstart hero. A running quickstart pins this view so
  // its progress has a home even after a remount.
  const qJob = runningQuickstart ?? null

  // A plugin engine that already serves models means setup is done, whatever llama.cpp's state. The hero
  // waits for the engines read (a failed read counts as no plugin models); a running quickstart does not.
  const pluginHasModels: boolean = (engines ?? []).some(
    engine => engine.name !== LLAMACPP_ENGINE && visibleEngineModels(engine).length > 0
  )

  const needsSetup = (!status.runtime_installed || status.models.length === 0) && !pluginHasModels
  // The setup hero is reserved for an automatic recommendation. A
  // spilled model remains visible below, but setup must not silently choose it.
  const heroModel = catalog.find(c => c.recommended && c.fits) ?? null

  // An active runtime install/update or model download needs the FULL pane
  // (its row lives there with its controls) — the setup hero must not hide
  // it on a remount.
  const otherActiveJob = jobs.some(
    j => (j.kind === 'runtime-install' || j.kind === 'model-download') && isActiveStatus(j.status)
  )

  const failedInstall: boolean = jobs.some(
    (job: LocalRuntimeJob): boolean => job.kind === 'runtime-install' && job.status === 'error'
  )

  if (
    (qJob || (needsSetup && !configure && heroModel && !enginesPending)) &&
    !otherActiveJob &&
    !installStarting &&
    !failedInstall
  ) {
    return (
      <LocalModelsQuickstart
        header={header}
        heroModel={heroModel}
        job={qJob}
        lastError={lastError}
        onConfigure={() => setConfigure(true)}
      />
    )
  }

  const sections = (
    <>
      <LocalModelsEnginesSection engines={engines} jobs={jobs} loading={enginesPending} />
      <LocalModelsRuntimeSection jobs={jobs} lastError={lastError} status={status} />
      <LocalModelsHardwareSection hardware={hardware} />
      <LocalModelsModelsSection
        catalog={catalog}
        engines={engines ?? []}
        jobs={jobs}
        lastError={lastError}
        status={status}
      />
      <LocalModelsBrowseSection />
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
