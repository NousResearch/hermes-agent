import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { useI18n } from '@/i18n'
import type { AgentPluginRow } from '@/store/agent-plugins'

/** True only for the backend's `idle` verdict on an enabled plugin. `unknown` (no observation window,
 *  e.g. a fresh install), `required` and `active` (background hooks count) never qualify. */
export function pluginMayBeUnused(agent: AgentPluginRow | null | undefined): boolean {
  return Boolean(agent && agent.status === 'enabled' && agent.activity?.state === 'idle')
}

/** What turning the plugin off takes away, read from the listing row (no extra request). */
export function pluginDisableReview(agent: AgentPluginRow) {
  return {
    servers: (agent.servers ?? []).map(server => server.name),
    settings: (agent.settings_schema ?? []).map(field => field.label || field.key),
    tools: agent.tools ?? []
  }
}

interface PluginUnusedControlProps {
  agent: AgentPluginRow
  disabled?: boolean
  /** Turning it off also turns off its desktop half, which is app-wide: every agent (profile) loses it. */
  desktopAppWide?: boolean
  onDisable: () => Promise<void> | void
}

/** "Unused for N days" marker that opens a dependency review; disabling happens only on confirm. */
export function PluginUnusedControl({ agent, desktopAppWide, disabled, onDisable }: PluginUnusedControlProps) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const [open, setOpen] = useState(false)

  if (!pluginMayBeUnused(agent)) {
    return null
  }

  const days = agent.activity?.window_days ?? 30
  const review = pluginDisableReview(agent)

  const groups = [
    [p.activityReviewTools, review.tools],
    [p.activityReviewServers, review.servers],
    [p.activityReviewSettings, review.settings]
  ] as const

  // An older backend omits `tools`: an empty list there is not a finding, so never claim nothing depends on it.
  const toolsUnknown = agent.tools === undefined
  const empty = groups.every(([, items]) => items.length === 0)

  return (
    <>
      <Badge asChild className="max-w-full hover:text-(--ui-text-secondary) disabled:opacity-50" variant="outline">
        <button
          aria-label={p.activityIdleHint(days)}
          data-testid="plugin-unused-marker"
          disabled={disabled}
          onClick={() => setOpen(true)}
          type="button"
        >
          <span className="truncate">{p.activityIdle(days)}</span>
        </button>
      </Badge>
      <ConfirmDialog
        confirmLabel={p.activityReviewConfirm}
        description={p.activityReviewBody(days)}
        onClose={() => setOpen(false)}
        onConfirm={onDisable}
        open={open}
        title={p.activityReviewTitle(agent.name)}
      >
        {desktopAppWide && (
          <p className="text-xs text-(--ui-text-secondary)" data-testid="plugin-disable-desktop-wide">
            {p.activityReviewDesktopAllProfiles}
          </p>
        )}
        {toolsUnknown && (
          <p className="text-xs text-(--ui-text-tertiary)" data-testid="plugin-disable-tools-unknown">
            {p.activityReviewToolsUnknown}
          </p>
        )}
        {empty ? (
          toolsUnknown ? null : <p className="text-xs text-(--ui-text-tertiary)">{p.activityReviewNothing}</p>
        ) : (
          <dl className="grid gap-2 text-xs" data-testid="plugin-disable-review">
            {groups.map(([label, items]) =>
              items.length ? (
                <div key={label}>
                  <dt className="font-medium text-(--ui-text-secondary)">{label}</dt>
                  <dd className="text-(--ui-text-tertiary)">{items.join(', ')}</dd>
                </div>
              ) : null
            )}
          </dl>
        )}
      </ConfirmDialog>
    </>
  )
}
