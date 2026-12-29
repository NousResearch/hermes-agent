import { useIsMutating } from '@tanstack/react-query'
import { type ReactElement, useState } from 'react'

import { Button } from '@/components/ui/button'
import { CheckCircle2, Download, Loader2, Pause, StopFilled, Zap } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { localModelsKey, runningRuntimeInstall, startLocalRuntimeInstall } from '@/store/local-runtime-jobs'
import type { LocalModelsStatus, LocalRuntimeJob } from '@/types/hermes'

import { LocalModelDownloadActions, LocalModelDownloadProgress } from './local-model-download-progress'
import { type LocalModelsActionScope, setServerRunning, useLocalModelsActionScope } from './local-models-actions'
import { LocalModelsSectionFrame } from './local-models-section'
import { ListRow, Pill } from './primitives'

export interface LocalModelsRuntimeSectionProps {
  status: LocalModelsStatus
  jobs: readonly LocalRuntimeJob[]
  lastError: LocalRuntimeJob | undefined
  hasLocalEndpoints: boolean
}

function runtimeTitle(
  copy: LocalModelsActionScope['copy'],
  status: LocalModelsStatus,
  hasLocalEndpoints: boolean
): string {
  const optional =
    hasLocalEndpoints && status.models.length === 0 && !status.runtime_installed && !status.server_running

  return optional ? copy.optionalRuntimeTitle : copy.runtimeTitle
}

// A repin under the same tag (a runtime library joining the archive set) is not "a newer build".
function updateDescription(copy: LocalModelsActionScope['copy'], status: LocalModelsStatus): string {
  return status.tag === status.configured_tag
    ? copy.updateSameBuildDetail(status.tag)
    : copy.updateDetail(status.configured_tag, status.tag)
}

interface ServerRowProps {
  scope: LocalModelsActionScope
  status: LocalModelsStatus
}

function ServerRow({ scope, status }: ServerRowProps): ReactElement {
  const { copy } = scope
  const [serverBusy, setServerBusy] = useState<boolean>(false)
  const Icon = status.server_running ? StopFilled : Zap

  async function handleServer(): Promise<void> {
    setServerBusy(true)

    try {
      await setServerRunning(scope, status.server_running ? 'stop' : 'start')
    } finally {
      setServerBusy(false)
    }
  }

  return (
    <ListRow
      action={
        <Button
          className={cn(serverBusy && '[&_svg]:animate-spin')}
          disabled={serverBusy}
          onClick={() => void handleServer()}
          size="sm"
          variant="outline"
        >
          {serverBusy ? <Loader2 /> : <Icon />}
          {status.server_running ? copy.stopServer : copy.startServer}
        </Button>
      }
      description={
        status.server_running
          ? copy.runtimeRunningDetail
          : copy.runtimeInstalledDetail(status.tag, status.runtime_backend ?? 'cpu')
      }
      title={status.runtime_installed ? copy.runtimeInstalled : copy.serverRunning}
    />
  )
}

export function LocalModelsRuntimeSection({
  status,
  jobs,
  lastError,
  hasLocalEndpoints
}: LocalModelsRuntimeSectionProps): ReactElement {
  const scope: LocalModelsActionScope = useLocalModelsActionScope()
  const { client, copy, owner } = scope
  const installStarting: boolean = useIsMutating({ mutationKey: localModelsKey(owner, 'install') }) > 0
  const rJob: LocalRuntimeJob | null = runningRuntimeInstall(jobs)

  // Up to date = the authority (status) says the configured tag is what's
  // serving. Shown whenever true — not only right after an update.
  const updateApplied = status.runtime_installed && !status.update_available && status.tag === status.configured_tag

  return (
    <LocalModelsSectionFrame
      aside={
        status.runtime_installed ? (
          <Pill tone="primary">
            {status.server_running ? copy.serverRunning : copy.runtimeReady(status.runtime_backend ?? '')}
          </Pill>
        ) : undefined
      }
      icon={Zap}
      meta={status.tag}
      title={runtimeTitle(copy, status, hasLocalEndpoints)}
    >
      {/* The shared server can be running on another profile's engine. */}
      {(status.runtime_installed || status.server_running) && <ServerRow scope={scope} status={status} />}

      {!status.runtime_installed && rJob && (
        <ListRow
          action={<LocalModelDownloadActions job={rJob} owner={owner} />}
          below={<LocalModelDownloadProgress job={rJob} />}
          description={rJob.detail || copy.installing}
          title={
            <span className="inline-flex items-center gap-2">
              {rJob.status === 'paused' ? (
                <Pause className="size-3.5" />
              ) : (
                <Loader2 className="size-3.5 animate-spin" />
              )}
              {copy.installing}
            </span>
          }
        />
      )}

      {!status.runtime_installed && !rJob && (
        <ListRow
          action={
            <Button disabled={installStarting} onClick={() => void startLocalRuntimeInstall(owner, client)} size="sm">
              <Download />
              {copy.installAction}
            </Button>
          }
          description={copy.installDetail}
          title={copy.installTitle}
        />
      )}

      {status.update_available && !rJob && (
        <ListRow
          action={
            <Button disabled={installStarting} onClick={() => void startLocalRuntimeInstall(owner, client)} size="sm">
              <Download />
              {copy.updateAction}
            </Button>
          }
          description={updateDescription(copy, status)}
          title={copy.updateTitle}
        />
      )}

      {rJob && status.runtime_installed && (
        <ListRow
          action={<LocalModelDownloadActions job={rJob} owner={owner} />}
          below={<LocalModelDownloadProgress job={rJob} />}
          description={rJob.detail || copy.updating}
          title={
            <span className="inline-flex items-center gap-2">
              {rJob.status === 'paused' ? (
                <Pause className="size-3.5" />
              ) : (
                <Loader2 className="size-3.5 animate-spin" />
              )}
              {copy.updating}
            </span>
          }
        />
      )}

      {updateApplied && (
        <ListRow
          description={copy.upToDateDetail(status.tag, status.runtime_backend ?? 'cpu')}
          title={
            <span className="inline-flex items-center gap-2">
              <CheckCircle2 className="size-4 text-ds-success" />
              {copy.upToDateTitle}
            </span>
          }
        />
      )}

      {lastError?.kind === 'runtime-install' && (
        <p className="global-settings-card-body text-[0.75rem] text-destructive">{lastError.error}</p>
      )}
    </LocalModelsSectionFrame>
  )
}
