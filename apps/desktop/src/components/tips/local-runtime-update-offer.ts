import { getLocalModelsJobs, getLocalModelsStatus } from '@/hermes'
import type { Translations } from '@/i18n/types'
import { queryClient } from '@/lib/query-client'
import { localTipDue } from '@/lib/tips/local-cta'
import { $activeGatewayRoute } from '@/store/gateway'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { localRuntimeInstallBusy, startLocalRuntimeInstall } from '@/store/local-runtime-jobs'
import { $connection } from '@/store/session'
import { $activeTip, $retiredTips, $tipsEnabled, $tipShownAt, dismissTip, showTip } from '@/store/tips'
import type { LocalModelsStatus, LocalRuntimeJob } from '@/types/hermes'

let snapshot: { readAt: number; status: LocalModelsStatus | null; jobs: LocalRuntimeJob[] } | null = null
let pending = false
let generation = 0

const closeUpdateTip = () => {
  if ($activeTip.get()?.tipId?.startsWith('local-runtime-update:')) {
    dismissTip()
  }
}

const reset = () => {
  generation++
  snapshot = null
  pending = false
  closeUpdateTip()
}

$connection.listen(reset)
$activeGatewayRoute.listen(reset)
$tipsEnabled.listen(enabled => {
  if (!enabled) {
    reset()
  }
})

const closeWhenBusy = (): void => {
  if (localRuntimeInstallBusy()) {
    reset()
  }
}

queryClient.getQueryCache().subscribe(closeWhenBusy)
queryClient.getMutationCache().subscribe(closeWhenBusy)

function isSnapshotOfferable(now: number): boolean {
  if (!snapshot || localRuntimeInstallBusy()) {
    return false
  }

  const { status, jobs } = snapshot

  if (jobs.some(job => job.status === 'running' && (job.kind === 'runtime-install' || job.kind === 'quickstart'))) {
    return false
  }

  if (!status || !status.enabled || !status.runtime_installed || !status.update_available) {
    return false
  }

  const tipId = `local-runtime-update:${status.configured_tag}`

  return !$retiredTips.get().includes(tipId) && localTipDue(now, $tipShownAt.get()[tipId])
}

/** How long `useTipRotation` should sleep before re-checking local-runtime
 *  updates. When a fresh cached snapshot is not offerable (e.g. already up to
 *  date or in cooldown), sleep until the cache expires instead of waking every
 *  second to hit-test the model pill anchor. */
export function localRuntimeUpdateNextCheckMs(minMs: number, now = Date.now()): number {
  if (!snapshot) {
    return minMs
  }

  const maxAge = snapshot.status ? 60_000 : 5_000
  const remaining = maxAge - (now - snapshot.readAt)

  if (remaining <= 0 || isSnapshotOfferable(now)) {
    return minMs
  }

  return Math.max(minMs, remaining + 50)
}

function runtimeTipContent(status: LocalModelsStatus | null, copy: Translations['tips']) {
  if (
    !status ||
    (!status.hyperflare_available && (!status.enabled || !status.runtime_installed || !status.update_available))
  ) {
    return null
  }

  const hyperflare = status.hyperflare_available
  const current = status.active_model_id
  if (hyperflare && current?.endsWith('-fast')) {
    return null
  }
  const standard = current?.toLowerCase().startsWith('qwen4-35b-a3b')
  const tipId = hyperflare
    ? `local-runtime-update:hyperflare-${standard ? 'fast' : current ? 'switch' : 'setup'}`
    : `local-runtime-update:${status.configured_tag}`

  const text = hyperflare
    ? {
        title: standard ? 'Try Fast Mode (Beta)' : current ? 'Try Qwen4' : 'Run models locally',
        text: standard
          ? 'Run Qwen4 35B with HyperFlare. Switch back anytime.'
          : 'Choose Qwen4 35B with the standard engine or Fast Mode.',
        action: standard ? 'Try Fast Mode' : 'Set up'
      }
    : copy.items['local-runtime-update']
  return { hyperflare, tipId, text }
}

export function offerLocalRuntimeUpdateTip(copy: Translations['tips'], openLocalModels: () => void): boolean {
  if (
    !$localModelsEnabled.get() ||
    !$tipsEnabled.get() ||
    $connection.get()?.mode !== 'local' ||
    localRuntimeInstallBusy()
  ) {
    return false
  }

  const maxAge = snapshot?.status ? 60_000 : 5_000

  if (snapshot && Date.now() - snapshot.readAt > maxAge) {
    snapshot = null
  }

  if (!snapshot) {
    if (!pending) {
      pending = true
      const request = generation
      void Promise.all([getLocalModelsStatus(), getLocalModelsJobs()])
        .then(([status, { jobs }]) => {
          if (request === generation) {
            snapshot = { status, jobs, readAt: Date.now() }
          }
        })
        .catch(() => {
          if (request === generation) {
            snapshot = { status: null, jobs: [], readAt: Date.now() }
          }
        })
        .finally(() => {
          if (request === generation) {
            pending = false
          }
        })
    }

    return true
  }

  // Reuse a fresh answer while the UI checks for a quiet moment each second.
  const { status, jobs } = snapshot

  if (jobs.some(job => job.status === 'running' && (job.kind === 'runtime-install' || job.kind === 'quickstart'))) {
    return false
  }

  const content = runtimeTipContent(status, copy)
  if (!content) {
    return false
  }
  const { hyperflare, tipId, text } = content

  if ($retiredTips.get().includes(tipId) || !localTipDue(Date.now(), $tipShownAt.get()[tipId])) {
    return false
  }

  const offeredIn = generation
  showTip({
    tipId,
    title: text.title,
    text: text.text,
    targets: ['[data-tour="model-pill"]'],
    side: 'top',
    action: {
      label: text.action,
      onSelect: () => {
        if (
          offeredIn !== generation ||
          !$tipsEnabled.get() ||
          !$localModelsEnabled.get() ||
          $connection.get()?.mode !== 'local' ||
          localRuntimeInstallBusy() ||
          $activeTip.get()?.tipId !== tipId
        ) {
          closeUpdateTip()

          return
        }

        dismissTip()
        openLocalModels()
        if (!hyperflare) {
          void startLocalRuntimeInstall()
        }
      }
    }
  })

  return true
}
