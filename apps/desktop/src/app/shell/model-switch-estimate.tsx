import type { ModelOptionProvider } from '@hermes/shared'
import { formatSwitchUsd, measuredSwitchPrefix, switchRewriteUsd } from '@hermes/shared/switch-cache-estimate'
import { useStore } from '@nanostores/react'
import type { ReactElement } from 'react'

import { useI18n } from '@/i18n'
import { $activeSessionId, $currentUsage } from '@/store/session'

interface ModelSwitchEstimateProps {
  /** The model the session runs now (its measured prompt is what a switch re-reads). */
  currentModel: string
  sessionId: null | string
  /** The highlighted row, when it is another model: priced at its listed input rate. */
  target?: null | { model: string; provider: ModelOptionProvider }
}

/** One muted line in the model picker, before any pick: what switching re-reads uncached. Reads the
 *  owner's last `session.usage` and the catalog already loaded; sends nothing. Absent when the size
 *  was not measured on the current model (a route change or compaction since) or is too small. */
export function ModelSwitchEstimate({
  currentModel,
  sessionId,
  target
}: ModelSwitchEstimateProps): null | ReactElement {
  const { t } = useI18n()
  const activeSessionId = useStore($activeSessionId)
  const current = useStore($currentUsage)
  // The active chat's usage mirror; a secondary tile's picker shows no estimate rather than another chat's.
  const usage = !sessionId || sessionId === activeSessionId ? current : null
  const tokens = measuredSwitchPrefix(usage, currentModel)

  if (tokens === null) {
    return null
  }

  const other = target && target.model !== currentModel ? target : null
  const pricing = other?.provider.pricing?.[other.model]
  const cost = other ? formatSwitchUsd(switchRewriteUsd(tokens, pricing?.input, Boolean(pricing?.free))) : ''

  return (
    <div className="px-2 py-1 text-xs text-(--ink-muted)" data-slot="model-switch-estimate">
      {t.shell.modelMenu.preSwitch(tokens.toLocaleString(), other?.model ?? '', cost)}
    </div>
  )
}
