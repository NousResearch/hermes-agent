import { backendScopeKey } from '@hermes/shared'
import { useStore } from '@nanostores/react'

import type { SettingsOwner } from '@/app/settings/profile-scope'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { type AgentPluginRow, isDesktopRelevantPlugin } from '@/store/agent-plugins'
import { $pluginReviewOwner, $pluginUpdateReviews } from '@/store/plugin-update-reviews'

/** Why a plugin's update waits for the person, with the backend's own reason; undefined when it does not. */
export function updateAttention(row: AgentPluginRow, p: Translations['skills']['plugins']): string | undefined {
  const status = row.update_review_status

  if (status !== 'needs_review' && status !== 'failed' && status !== 'needs_hermes') {
    return undefined
  }

  const label = { failed: p.reviewFailed, needs_hermes: p.reviewNeedsHermes, needs_review: p.reviewNeeded }[status]

  return row.update_review_detail ? `${label} ${row.update_review_detail}` : label
}

/** Whether to offer Update. The backend refuses one this Hermes is too old for: the row says so instead. */
export const offersUpdate = (row: AgentPluginRow): boolean =>
  Boolean(row.update_available) && row.update_review_status !== 'needs_hermes'

/** Changes with an agent's known reviews, so a page that lists its plugins knows to read them again. No `owner`:
 *  the classic page, on the window's own connection. */
export function usePluginReviewToken(owner: SettingsOwner | undefined, profile: null | string): string {
  const reviews = useStore($pluginUpdateReviews)
  const shown = useStore($pluginReviewOwner)
  const key = owner
    ? backendScopeKey(owner.connectionId, owner.profile)
    : backendScopeKey(shown?.connectionId, profile ?? shown?.profile)

  return JSON.stringify(reviews[key]?.reviews.map(review => review.revision) ?? [])
}

/** Above the plugin list: every update that waits for the person, each with its reason. */
export function PluginReviewNotice({ rows }: { rows: readonly AgentPluginRow[] }) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const waiting = rows.filter(row => isDesktopRelevantPlugin(row) && updateAttention(row, p))

  if (!waiting.length) {
    return null
  }

  return (
    <Alert className="mx-6 mt-3 w-auto shrink-0" data-slot="plugin-review-notice" role="status">
      <Codicon name="info" />
      <AlertTitle>{p.reviewSection}</AlertTitle>
      <AlertDescription>
        <ul className="max-h-32 w-full overflow-y-auto">
          {waiting.map(row => (
            <li className="break-words" key={row.key ?? row.name}>
              <span className="font-medium text-foreground">{row.name}</span> {updateAttention(row, p)}
            </li>
          ))}
        </ul>
      </AlertDescription>
    </Alert>
  )
}

/** The same reason in one plugin's own details. */
export function PluginReviewReason({ row }: { row: AgentPluginRow | null }) {
  const { t } = useI18n()
  const reason = row && updateAttention(row, t.skills.plugins)

  return reason ? <p className="text-xs break-words text-(--ui-text-secondary)">{reason}</p> : null
}
