import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { AlertTriangle, RefreshCw } from '@/lib/icons'
import { reloadAgentPlugin } from '@/store/agent-plugin-reload'
import type { AgentPluginRow, GatewayRequest } from '@/store/agent-plugins'
import { notify } from '@/store/notifications'

import { Pill } from '../../settings/primitives'

type PluginsCopy = Translations['skills']['plugins']

/** What the row says about the code its agent runs: nothing while it runs the files on disk (a held pin
 *  included: that is a choice about the disk, not breakage), else which revision runs and which is on
 *  disk (`stale`), or why the last load failed (`failed`). */
export type PluginLoadView =
  | { kind: 'failed'; error: string }
  | { kind: 'none' }
  | { kind: 'stale'; onDisk: string; running: string }

const revisionLabel = (version: null | string | undefined, digest: null | string | undefined) =>
  [version ? `v${version}` : '', (digest ?? '').slice(0, 8)].filter(Boolean).join(' · ')

export function pluginLoadView(row: AgentPluginRow | null | undefined): PluginLoadView {
  if (row?.load_state === 'stale') {
    return {
      kind: 'stale',
      running: revisionLabel(row.loaded_version, row.loaded_digest),
      onDisk: revisionLabel(row.version, row.disk_digest)
    }
  }

  if (row?.load_state === 'failed') {
    return { kind: 'failed', error: row.load_error ?? '' }
  }

  return { kind: 'none' }
}

/** Reload, then say what the backend read back: only an explicit `current` row counts as done; a row
 *  with no load state (the reload left the plugin not running) is reported as unverified. */
export async function runPluginReload(
  request: GatewayRequest,
  row: Pick<AgentPluginRow, 'key' | 'name'>,
  scope: null | string,
  p: PluginsCopy
): Promise<void> {
  if (!row.key) {
    return
  }

  const result = await reloadAgentPlugin(request, row.key, p.reloadFailed(row.name), scope)

  if (!result.ok) {
    return
  }

  if (result.loadState === 'failed') {
    notify({ kind: 'error', message: p.loadFailedTip(row.name, result.loadError ?? '') })
  } else if (result.loadState === 'stale') {
    notify({ kind: 'warning', message: p.reloadStillStale(row.name) })
  } else if (result.loadState !== 'current') {
    notify({ kind: 'warning', message: p.reloadUnverified(row.name) })
  } else if (result.restartRequired) {
    notify({ kind: 'warning', message: p.reloadRestartRequired(row.name) })
  } else {
    notify({ kind: 'success', message: p.reloaded(row.name) })
  }
}

/** The title-line badge for a row whose agent runs other code than its disk holds. */
export function PluginLoadStateBadge({ row }: { row: AgentPluginRow | null | undefined }) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const view = pluginLoadView(row)

  if (view.kind === 'none' || !row) {
    return null
  }

  const label = view.kind === 'stale' ? p.loadStale : p.loadFailedBadge
  const tip = view.kind === 'stale' ? p.loadStaleTip(row.name, view.running, view.onDisk) : p.loadFailedTip(row.name, view.error)

  return (
    <Tip label={tip}>
      <span className="inline-flex shrink-0">
        <Pill data-slot="plugin-load-state-badge" tone="warn">
          <AlertTriangle aria-hidden className="size-3" />
          {label}
        </Pill>
      </span>
    </Tip>
  )
}

/** The detail pane's explanation plus the one action that fixes it without a reinstall. */
export function PluginLoadStateNotice({
  row,
  busy,
  onReload
}: {
  row: AgentPluginRow | null | undefined
  busy: boolean
  onReload: () => void
}) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const view = pluginLoadView(row)

  if (view.kind === 'none' || !row) {
    return null
  }

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-ds-warning/40 bg-ds-warning/10 px-3 py-2 text-xs text-foreground"
      data-slot="plugin-load-state-notice"
      role="status"
    >
      <span className="inline-flex min-w-0 items-center gap-2">
        <AlertTriangle aria-hidden className="size-3.5 shrink-0 text-ds-warning" />
        <span className="break-words">
          {view.kind === 'stale'
            ? p.loadStaleTip(row.name, view.running, view.onDisk)
            : p.loadFailedTip(row.name, view.error)}
        </span>
      </span>
      <Tip label={p.reloadFromDiskTip}>
        <span>
          <Button disabled={busy || !row.key} onClick={onReload} size="xs" variant="secondary">
            <RefreshCw className={busy ? 'animate-spin' : undefined} />
            {p.reloadFromDisk}
          </Button>
        </span>
      </Tip>
    </div>
  )
}
